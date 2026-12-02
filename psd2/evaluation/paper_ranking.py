"""Gallery evidence and per-image score fusion for the paper-aligned retrieval path."""
import hashlib

import numpy as np
import torch
from psd2.utils import comm


VISUAL_FIELDS = {
    "nodes": "paper_visual_nodes",
    "reliability": "paper_visual_reliability",
    "relations": "paper_visual_relations",
    "bindings": "paper_visual_bindings",
    "cue": "paper_visual_cue",
}


def gallery_model_signature(model):
    """Identify the actual weights used to produce the persistent gallery cache."""
    model = getattr(model, "module", model)
    digest = hashlib.sha256()
    # Confidence weighting and cue pooling change cached tensors even if every
    # parameter matches. Regenerate the gallery when either setting changes.
    graph = getattr(model, "paper_graph", None)
    mix = getattr(graph, "cue_structure_mix", 0.0)
    digest.update(f"CLING-gallery-v2 cws={getattr(model, 'cws', None)} cue_mix={mix!r}\n".encode())
    for name, value in model.state_dict().items():
        tensor = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
        digest.update(f"{name}:{tuple(value.shape)}:{value.dtype}\n".encode())
        digest.update(memoryview(tensor.numpy()))
    # DDP can keep small rank-local buffers. The whole rank set identifies the gallery.
    return tuple(comm.all_gather(digest.hexdigest()))


def query_graph_fields(pred):
    names = ("paper_text_nodes", "paper_text_mask", "paper_query_cue")
    if not all(pred.has(name) for name in names):
        raise ValueError("Paper retrieval requires text-role nodes, their mask and the query cue from the current model.")
    return {
        "nodes": pred.paper_text_nodes.reshape(1, *pred.paper_text_nodes.shape[-2:]),
        "mask": pred.paper_text_mask.reshape(1, -1).bool(),
        "cue": pred.paper_query_cue.reshape(-1),
    }


def gallery_graph_fields(entry, keep):
    if not isinstance(entry, dict) or any(entry.get(name) is None for name in VISUAL_FIELDS.values()):
        raise ValueError("Paper role evidence is missing from the gallery cache. Evaluate the gallery with the current model first.")
    return {key: entry[name][keep] for key, name in VISUAL_FIELDS.items()}


def blend_scores(legacy, paper, mix, *, additive=False):
    """In additive mode, paper contains only the new graph and residual terms."""
    if mix == 0.0:
        return legacy
    if additive:
        return legacy + mix * paper
    if mix == 1.0:
        return paper
    return torch.lerp(legacy, paper, mix)


def paper_image_scores(graph, query, visual, similarity, lambda_g, lambda_r, *, include_base=True):
    from cling.method import residual_scores

    graph_term = lambda_g * graph.score(query, visual)
    prior = similarity + graph_term
    residual = residual_scores(query["cue"], visual["cue"], prior)
    return (prior if include_base else graph_term) + lambda_r * residual


def retrieval_iou_threshold(width_height, strict):
    wh = width_height.reshape(-1, 2).float()
    fixed = wh.new_full((wh.shape[0],), 0.5)
    if strict:
        return fixed
    return torch.minimum(fixed, wh.prod(dim=1) / (wh + 10).prod(dim=1))


class PaperGalleryIndex:
    """Score graph edges once per detection, then remove a separate direction in every image."""

    def __init__(self, evaluator, gallery):
        device = gallery.feat.device
        parts = {key: [] for key in VISUAL_FIELDS}
        by_length = {}
        for image_id, (start, end) in gallery.image_to_slice.items():
            if image_id not in evaluator.infs:
                raise ValueError(f"Paper gallery is missing image {image_id!r}.")
            if start == end:
                continue
            entry = evaluator.infs[image_id]
            fields = gallery_graph_fields(entry, entry["scores"].reshape(-1) >= gallery.score_thred)
            if fields["nodes"].shape[0] != end - start:
                raise ValueError(f"Paper gallery rows do not match the retained detections in {image_id!r}.")
            for key, values in fields.items():
                parts[key].append(values)
            by_length.setdefault(end - start, []).append(start)
        self.visual = {key: torch.cat(values).to(device) for key, values in parts.items() if values}
        self.groups = [
            torch.tensor(starts, device=device)[:, None] + torch.arange(length, device=device)[None, :]
            for length, starts in by_length.items() if length > 1
        ]

    def _scores(self, evaluator, gallery, query, feat, rows, groups):
        from cling.method import residual_scores

        device = gallery.feat.device
        query = {key: value.to(device) for key, value in query.items()}
        feat = feat.reshape(-1).to(gallery.feat)
        count = len(rows) if rows is not None else len(gallery.feat)
        similarity = gallery.feat.new_empty(count)
        graph_term = torch.empty_like(similarity)
        # Bound the temporary [detections, roles, channels] tensors in the graph scorer.
        for start in range(0, len(graph_term), 1024):
            end = min(start + 1024, len(graph_term))
            selected = rows[start:end] if rows is not None else slice(start, end)
            visual = {key: value[selected] for key, value in self.visual.items() if key != "cue"}
            similarity[start:end] = gallery.feat[selected] @ feat
            graph_term[start:end] = evaluator.paper_lambda_g * evaluator.paper_graph.score(query, visual)
        prior = similarity + graph_term
        final = graph_term if evaluator.paper_additive else prior.clone()
        for indices in groups:
            # Every row describes exactly one complete image, with no padded candidates.
            selected = rows[indices] if rows is not None else indices
            residual = residual_scores(query["cue"], self.visual["cue"][selected], prior[indices])
            final[indices] += evaluator.paper_lambda_r * residual
        return final

    def match(self, evaluator, gallery, query, feat, legacy):
        if legacy.numel() == 0:
            return legacy
        final = self._scores(evaluator, gallery, query, feat, None, self.groups)
        return blend_scores(legacy, final, evaluator.paper_rank_mix, additive=evaluator.paper_additive)

    def match_subset(self, evaluator, gallery, query, feat, image_ids):
        """Compute Eq. 13 only on the images admitted by this query's CUHK protocol."""
        result = gallery.feat.new_zeros(len(gallery.feat))
        ranges = np.asarray([gallery.image_to_slice[name] for name in dict.fromkeys(image_ids)],
                            dtype=np.int64).reshape(-1, 2)
        lengths = ranges[:, 1] - ranges[:, 0]
        offsets = lengths.cumsum() - lengths
        count = int(lengths.sum())
        if not count:
            return result
        rows = np.arange(count) + np.repeat(ranges[:, 0] - offsets, lengths)
        device = result.device
        rows = torch.from_numpy(rows).to(device)
        groups = [
            torch.from_numpy(offsets[lengths == n]).to(device)[:, None] + torch.arange(int(n), device=device)
            for n in np.unique(lengths) if n > 1
        ]
        result[rows] = self._scores(evaluator, gallery, query, feat, rows, groups)
        return result

