"""Gallery indexing and query scoring shared by CUHK-SYSU and PRW."""

import torch
import torch.nn.functional as F


def collate_records(batch):
    """Keep records intact when a Windows data-loader worker unpickles the collator."""
    return batch


def evaluation_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _move_struct_to_device(struct, device):
    if struct is None:
        return None
    if torch.is_tensor(struct):
        return struct.to(device, non_blocking=True)
    moved = {}
    for key, value in struct.items():
        moved[key] = _move_struct_to_device(value, device)
    return moved


def _stack_query_struct_batch(records):
    stacked = {}
    for side in ("a", "r"):
        side_structs = [
            record["q_struct"].get(side)
            if record["q_struct"] is not None
            else None
            for record in records
        ]
        if any(
            struct is None or struct.get("norm") is None for struct in side_structs
        ):
            return None

        norm_shapes = {tuple(struct["norm"].shape) for struct in side_structs}
        if len(norm_shapes) != 1:
            return None
        norm = torch.stack([struct["norm"] for struct in side_structs], dim=0)

        rel_values = [struct.get("rel") for struct in side_structs]
        rel = None
        if all(value is not None for value in rel_values):
            rel_shapes = {tuple(value.shape) for value in rel_values}
            if len(rel_shapes) != 1:
                return None
            rel = torch.stack(rel_values, dim=0)
        elif any(value is not None for value in rel_values):
            return None

        stacked[side] = {"norm": norm, "rel": rel}
    return stacked


def _stack_query_residual_batch(eval_ref, records):
    values = []
    for record in records:
        value = record.get("q_residual_evidence")
        if value is None:
            q_nodes_a = record.get("q_nodes_a")
            q_nodes_r = record.get("q_nodes_r")
            if q_nodes_a is None or q_nodes_r is None:
                return None
            value = eval_ref._residual_evidence_from_nodes(q_nodes_a, q_nodes_r)
        if value is None:
            return None
        values.append(value)
    shapes = {tuple(value.view(-1).shape) for value in values}
    if len(shapes) != 1:
        return None
    return torch.stack([value.view(-1) for value in values], dim=0)


class GalleryIndex:
    """Index retained detections by image and score them for both search protocols."""

    def __init__(self, eval_ref, gallery_image_ids, score_thred):
        self.score_thred = score_thred
        self.image_ids = []
        self.image_to_slice = {}
        self.struct_supported = True

        det_parts = []
        feat_parts = []
        struct_a_parts = []
        struct_r_parts = []
        residual_evidence_parts = []
        total = 0
        use_nodes = eval_ref.needs_legacy_scores

        for img_id in gallery_image_ids:
            self.image_ids.append(img_id)
            start = total
            if img_id not in eval_ref.infs:
                self.image_to_slice[img_id] = (start, start)
                continue

            img_save_all = eval_ref.infs[img_id]
            if isinstance(img_save_all, dict):
                scores = img_save_all["scores"].view(-1)
                boxes = img_save_all["boxes"]
                keep = scores >= score_thred
                if boxes.numel() == 0 or keep.sum().item() == 0:
                    det = boxes.new_zeros((0, 5))
                    feats = img_save_all["reid_feats"].new_zeros(
                        (0, img_save_all["reid_feats"].shape[-1])
                    )
                    nodes_a = None
                    nodes_r = None
                    residual_evidence = None
                else:
                    det = torch.cat([boxes[keep], scores[keep].unsqueeze(1)], dim=-1)
                    feats = img_save_all["reid_feats"][keep]
                    nodes_a_all = img_save_all.get("graph_nodes_a", None)
                    nodes_r_all = img_save_all.get("graph_nodes_r", None)
                    nodes_a = nodes_a_all[keep] if nodes_a_all is not None else None
                    nodes_r = nodes_r_all[keep] if nodes_r_all is not None else None
                    residual_evidence_all = img_save_all.get("residual_evidence", None)
                    residual_evidence = residual_evidence_all[keep] if residual_evidence_all is not None else None
            else:
                keep = img_save_all[:, 4] >= score_thred
                filtered = img_save_all[keep]
                det = filtered[:, :5]
                feats = filtered[:, 5:]
                nodes_a = None
                nodes_r = None
                residual_evidence = None

            num_det = int(det.shape[0])
            if num_det > 0:
                det_parts.append(det.contiguous())
                feat_parts.append(feats.contiguous())
                if residual_evidence is not None:
                    residual_evidence_parts.append(residual_evidence.contiguous())
                if use_nodes:
                    if nodes_a is None or nodes_r is None:
                        self.struct_supported = False
                    else:
                        norm_a = F.normalize(nodes_a.contiguous(), dim=-1).float()
                        norm_r = F.normalize(nodes_r.contiguous(), dim=-1).float()
                        struct_a_parts.append(norm_a)
                        struct_r_parts.append(norm_r)
            total += num_det
            self.image_to_slice[img_id] = (start, total)

        if feat_parts:
            self.det = torch.cat(det_parts, dim=0)
            self.feat = torch.cat(feat_parts, dim=0)
        else:
            self.det = torch.empty((0, 5), dtype=torch.float32)
            self.feat = torch.empty((0, 0), dtype=torch.float32)

        self.struct_a = None
        self.struct_r = None
        self.residual_evidence = None
        if residual_evidence_parts and sum(x.shape[0] for x in residual_evidence_parts) == total:
            self.residual_evidence = torch.cat(residual_evidence_parts, dim=0)
        if use_nodes and total > 0:
            if (
                self.struct_supported
                and struct_a_parts
                and sum(x.shape[0] for x in struct_a_parts) == total
                and sum(x.shape[0] for x in struct_r_parts) == total
            ):
                self.struct_a = {
                    "norm": torch.cat(struct_a_parts, dim=0),
                }
                self.struct_r = {
                    "norm": torch.cat(struct_r_parts, dim=0),
                }
            else:
                self.struct_supported = False

    @property
    def num_dets(self):
        return int(self.det.shape[0])

    def to(self, device):
        self.det = self.det.to(device, non_blocking=True)
        self.feat = self.feat.to(device, non_blocking=True)
        self.struct_a = _move_struct_to_device(self.struct_a, device)
        self.struct_r = _move_struct_to_device(self.struct_r, device)
        if self.residual_evidence is not None:
            self.residual_evidence = self.residual_evidence.to(device, non_blocking=True)
        return self

    def _residual_gallery_evidence(self, eval_ref, start, end):
        if self.residual_evidence is not None:
            return self.residual_evidence[start:end]
        if self.struct_a is None or self.struct_r is None:
            return None
        return eval_ref._residual_evidence_from_nodes(
            self.struct_a["norm"][start:end],
            self.struct_r["norm"][start:end],
        )

    def _residual_scores_for_slices(self, eval_ref, sim, q_nodes_a, q_nodes_r, q_residual_evidence):
        raw_q_evidence = eval_ref._residual_evidence_from_nodes(q_nodes_a, q_nodes_r)
        if q_residual_evidence is None and raw_q_evidence is None:
            return None
        residual_scores = torch.zeros_like(sim)
        has_scores = False
        for start, end in self.image_to_slice.values():
            if end <= start:
                continue
            g_evidence = self._residual_gallery_evidence(eval_ref, start, end)
            q_evidence = q_residual_evidence if self.residual_evidence is not None else raw_q_evidence
            if q_evidence is None:
                q_evidence = raw_q_evidence if raw_q_evidence is not None else q_residual_evidence
            scores = eval_ref._residual_evidence_score_from_evidence(
                q_evidence,
                g_evidence,
                base_scores=sim[start:end],
            )
            if scores is None:
                continue
            residual_scores[start:end] = scores.to(device=sim.device, dtype=sim.dtype)
            has_scores = True
        return residual_scores if has_scores else None

    def compute_scores(
        self, eval_ref, feat_q, q_nodes_a, q_nodes_r, q_struct, q_residual_evidence, chunk_size
    ):
        if self.num_dets == 0:
            return self.feat.new_zeros((0,))

        qv = eval_ref._normalize_query_feat(feat_q).to(
            device=self.feat.device, dtype=self.feat.dtype, non_blocking=True
        )
        sim = torch.mv(self.feat, qv.view(-1))

        if not eval_ref.needs_legacy_scores:
            return sim
        final = sim
        if q_nodes_a is None or q_nodes_r is None or q_struct is None:
            q_struct = None
        elif not self.struct_supported or self.struct_a is None or self.struct_r is None:
            raise RuntimeError(
                "Gallery mixes detections with and without graph-node entries"
            )
        if q_struct is not None:
            q_struct = _move_struct_to_device(q_struct, self.feat.device)
            chunk_size = max(1, int(chunk_size))
            struct_scores = torch.empty_like(sim)
            for start in range(0, self.num_dets, chunk_size):
                end = min(self.num_dets, start + chunk_size)
                gallery_entry = {
                    "struct_a": {"norm": self.struct_a["norm"][start:end]},
                    "struct_r": {"norm": self.struct_r["norm"][start:end]},
                }
                scores = eval_ref._struct_scores_many_prepared(q_struct, gallery_entry)
                if scores is None:
                    scores = sim.new_zeros((end - start,), dtype=torch.float32)
                struct_scores[start:end] = scores.to(dtype=sim.dtype)
            final = final + eval_ref.lambda_g * struct_scores
        if eval_ref.paper_rank_mix and eval_ref.lambda_r == 0:
            return final
        residual_scores = self._residual_scores_for_slices(
            eval_ref, sim, q_nodes_a, q_nodes_r, q_residual_evidence
        )
        if residual_scores is not None:
            final = final + eval_ref.lambda_r * residual_scores
        return final

    def compute_scores_batched(self, eval_ref, feat_q_batch, q_struct_batch, q_residual_evidence_batch, chunk_size):
        if feat_q_batch.ndim == 1:
            feat_q_batch = feat_q_batch.view(1, -1)
        qv = feat_q_batch.view(feat_q_batch.shape[0], -1).to(
            device=self.feat.device, dtype=self.feat.dtype, non_blocking=True
        )
        if self.num_dets == 0:
            return self.feat.new_zeros((qv.shape[0], 0))

        sim = torch.mm(qv, self.feat.t())
        if not eval_ref.needs_legacy_scores:
            return sim
        final = sim
        if q_struct_batch is not None:
            if not self.struct_supported or self.struct_a is None or self.struct_r is None:
                raise RuntimeError(
                    "Gallery mixes detections with and without graph-node entries"
                )
            q_struct_batch = _move_struct_to_device(q_struct_batch, self.feat.device)
            chunk_size = max(1, int(chunk_size))
            struct_scores = torch.empty_like(sim)
            for start in range(0, self.num_dets, chunk_size):
                end = min(self.num_dets, start + chunk_size)
                gallery_entry = {
                    "struct_a": {"norm": self.struct_a["norm"][start:end]},
                    "struct_r": {"norm": self.struct_r["norm"][start:end]},
                }
                scores = eval_ref._struct_scores_batch_prepared(
                    q_struct_batch, gallery_entry
                )
                if scores is None:
                    scores = sim.new_zeros((qv.shape[0], end - start), dtype=torch.float32)
                struct_scores[:, start:end] = scores.to(dtype=sim.dtype)
            final = final + eval_ref.lambda_g * struct_scores
        if eval_ref.paper_rank_mix and eval_ref.lambda_r == 0:
            return final
        if q_residual_evidence_batch is not None:
            q_residual_evidence_batch = q_residual_evidence_batch.to(
                device=self.feat.device,
                dtype=self.feat.dtype,
                non_blocking=True,
            )
            residual_scores = torch.zeros_like(sim)
            for q_idx in range(qv.shape[0]):
                scores_i = self._residual_scores_for_slices(
                    eval_ref,
                    sim[q_idx],
                    None,
                    None,
                    q_residual_evidence_batch[q_idx],
                )
                if scores_i is not None:
                    residual_scores[q_idx] = scores_i
            final = final + eval_ref.lambda_r * residual_scores
        return final

    def query_scores(self, eval_ref, records, batch_size, chunk_size):
        """Yield each query and its scores in input order, including non-batchable queries."""
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            features = torch.stack([eval_ref._normalize_query_feat(row["feat_q"]) for row in batch])
            structure = _stack_query_struct_batch(batch)
            residual = _stack_query_residual_batch(eval_ref, batch)
            if structure is None or residual is None:
                for row in batch:
                    scores = self.compute_scores(
                        eval_ref, row["feat_q"], row["q_nodes_a"], row["q_nodes_r"],
                        row["q_struct"], row.get("q_residual_evidence"), chunk_size,
                    )
                    yield row, scores
            else:
                scores = self.compute_scores_batched(eval_ref, features, structure, residual, chunk_size)
                yield from zip(batch, scores)
