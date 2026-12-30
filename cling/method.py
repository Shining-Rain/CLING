"""Instance-bound graph evidence, residual ranking and training objectives for CLING."""

from itertools import combinations

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from psd2.utils import comm
from psd2.utils.simple_tokenizer import SimpleTokenizer


TEXT_ROLES = ("person", "head", "upper", "lower", "shoes", "bag", "action", "context")
VISUAL_ROLES = ("global", "head", "upper", "lower", "shoes", "bag", "context")

ROLE_LEXICON = {
    "person": ("person", "man", "woman", "boy", "girl", "people", "pedestrian"),
    "head": (
        "head", "hair", "haired", "hat", "cap", "face", "glasses",
        "eyeglasses", "sunhat", "ballcap", "blackcap", "longhair", "blondhair",
    ),
    "upper": (
        "shirt",
        "tshirt",
        "t-shirt",
        "top",
        "jacket",
        "coat",
        "hoodie",
        "sweater",
        "blouse",
        "uniform",
        "sleeve",
        "shirts", "tshirts", "sleeves", "sleeved", "sleeveless", "cardigan", "sweatshirt",
        "undershirt", "overshirt", "teeshirt", "tanktop", "overcoat", "raincoat", "waistcoat",
    ),
    "lower": (
        "pants", "trousers", "jeans", "shorts", "skirt", "legging",
        "trouser", "skirts", "leggings", "miniskirt", "underskirt", "sweatpants", "bluejeans",
    ),
    "shoes": (
        "shoe", "shoes", "sneaker", "sneakers", "boot", "boots", "sandal", "sandals",
        "slipper", "slippers", "heels", "heeled",
    ),
    "bag": (
        "bag", "backpack", "handbag", "purse", "sling", "case",
        "bags", "backpacks", "handbags", "purses", "briefcase", "bookbag",
        "schoolbag", "shoulderbag", "waistbag", "totebag", "rollerbag",
    ),
    "action": (
        "walking", "standing", "running", "riding", "holding", "carrying", "sitting",
        "folding hands", "folding her hands", "folding his hands", "folding their hands",
        "folding arms", "folding her arms", "folding his arms", "folding their arms",
        "hands folded", "hands are folded", "arms folded", "arms are folded",
    ),
    "context": ("background", "near", "beside", "behind", "front", "left", "right", "surrounded by"),
}


def build_cue_projection(input_dim: int, output_dim: int) -> nn.Module:
    """Project text or visual cues into the shared cue space."""
    return nn.Sequential(
        nn.Linear(input_dim, output_dim),
        nn.LayerNorm(output_dim),
        nn.GELU(),
        nn.Linear(output_dim, output_dim),
    )


def _spatial_layout(height, width):
    """Return row-major (x, y) centers and normalized spatial priors for each role."""
    y, x = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")

    def gaussian(values, center, sigma):
        return (-0.5 * ((values - center) / sigma).square()).exp()

    border = (1 - 4 * torch.stack((x, 1 - x, y, 1 - y)).amin(dim=0)).clamp_min(0)
    side = torch.maximum(gaussian(x, 0.12, 0.18), gaussian(x, 0.88, 0.18))
    priors = torch.stack((
        torch.ones_like(x), gaussian(y, 0.12, 0.18),
        gaussian(y, 0.36, 0.20) * gaussian(x, 0.50, 0.42),
        gaussian(y, 0.66, 0.20) * gaussian(x, 0.50, 0.42),
        gaussian(y, 0.92, 0.12), gaussian(y, 0.42, 0.26) * side,
        border + 0.05,
    )).flatten(1)
    return torch.stack((x, y), dim=-1).flatten(0, 1), priors / priors.sum(dim=1, keepdim=True)


class PaperGraph(nn.Module):
    """All graph dictionaries are batch-first. Visual edge responses can be cached per RoI."""

    def __init__(
        self, text_dim=1024, roi_dim=2048, graph_dim=1024, cue_dim=512,
        *, prototype_temperature=0.12, margin=0.2, relation_weight=0.25,
        binding_weight=0.25, prototype_relation_weight=0.005, prototype_binding_weight=0.005,
        cue_structure_mix=0.01,
    ):
        super().__init__()
        self.cue_structure_mix = float(cue_structure_mix)
        if not 0.0 <= self.cue_structure_mix <= 1.0:
            raise ValueError("cue_structure_mix must be finite and between 0 and 1.")
        self.text_proj = nn.Linear(text_dim, graph_dim)
        self.roi_proj = nn.Linear(roi_dim, graph_dim)
        self.text_queries = nn.Parameter(torch.randn(len(TEXT_ROLES), graph_dim) * 0.02)
        self.visual_queries = nn.Parameter(torch.randn(len(VISUAL_ROLES), graph_dim) * 0.02)
        self.attention_scale = graph_dim ** -0.5
        self.prototype_temperature = prototype_temperature
        self.margin = margin
        self.relation_weight = relation_weight
        self.binding_weight = binding_weight
        self.prototype_relation_weight = prototype_relation_weight
        self.prototype_binding_weight = prototype_binding_weight

        tokenizer = SimpleTokenizer()
        self.sot = tokenizer.encoder["<|startoftext|>"]
        self.eot = tokenizer.encoder["<|endoftext|>"]
        # CLIP marks the last piece of each word with </w>. Keep full sequences
        # so that neither a hyphen from "t-shirt" nor a fragment of "legging" is a cue.
        word_end = [tokenizer.decoder[i].endswith("</w>") for i in range(len(tokenizer.encoder))]
        self.register_buffer("word_end", torch.tensor(word_end), persistent=False)
        lexicon = torch.zeros(len(tokenizer.encoder), len(TEXT_ROLES), dtype=torch.bool)
        sequences = {}
        for role, words in ROLE_LEXICON.items():
            column = TEXT_ROLES.index(role)
            for word in words:
                ids = tokenizer.encode(word)
                if len(ids) == 1:
                    lexicon[ids[0], column] = True
                else:
                    sequences.setdefault(len(ids), []).append((ids, column))
        self.register_buffer("lexicon", lexicon, persistent=False)
        self._sequence_lengths = tuple(sequences)
        for length, entries in sequences.items():
            patterns, columns = zip(*entries)
            roles = F.one_hot(torch.tensor(columns), len(TEXT_ROLES)).bool()
            self.register_buffer(f"patterns_{length}", torch.tensor(patterns), persistent=False)
            self.register_buffer(f"roles_{length}", roles, persistent=False)

        # Relation types are above, wearing, attachment and context, in that order.
        # Coordinates and all edges are in visual-role order (global/head/.../context).
        relations = [(1, 2, 0), (2, 3, 0), (3, 4, 0)]
        relations += [(0, role, 1) for role in (1, 2, 3, 4)]
        relations += [(0, 5, 2), (0, 6, 3)]
        self.register_buffer("relation_edges", torch.tensor(relations), persistent=False)
        self.register_buffer("binding_edges", torch.tensor(list(combinations(range(6), 2))), persistent=False)
        self.register_buffer("map_text_to_visual", torch.tensor([0, 1, 2, 3, 4, 5, 0, 6]), persistent=False)
        endpoints = torch.cat((self.relation_edges[:, :2], self.binding_edges))
        self.register_buffer("cue_edge_endpoints", endpoints, persistent=False)
        # Each edge contributes half of each endpoint node. Pool coefficients
        # first so readout does not materialize [candidates, edges, graph_dim].
        incidence = F.one_hot(endpoints, len(VISUAL_ROLES)).sum(dim=1).float() * 0.5
        self.register_buffer("cue_edge_incidence", incidence, persistent=False)
        membership = F.one_hot(self.map_text_to_visual, len(VISUAL_ROLES)).float()
        self.register_buffer("cue_text_membership", membership, persistent=False)
        centers, priors = _spatial_layout(16, 8)
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("log_priors", (priors + 1e-6).log(), persistent=False)

        self.reliability = nn.Sequential(nn.Linear(graph_dim + 2, 256), nn.GELU(), nn.Linear(256, 1))
        self.relation_type = nn.Embedding(4, 32)
        self.relation = nn.Sequential(nn.Linear(4 * graph_dim + 32, 512), nn.GELU(), nn.Linear(512, 1))
        self.binding = nn.Sequential(nn.Linear(4 * graph_dim, 512), nn.GELU(), nn.Linear(512, 1))
        self.query_projection = build_cue_projection(2 * graph_dim, cue_dim)
        self.candidate_projection = build_cue_projection(2 * graph_dim, cue_dim)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # The previous relation head used [pair, rho_left, rho_right, type].
        # Migrate only that layout. Let PyTorch report any unrelated mismatch.
        key = prefix + "relation.0.weight"
        weight = state_dict.get(key)
        rows, cols = self.relation[0].weight.shape
        if isinstance(weight, torch.Tensor) and weight.shape == (rows, cols + 2):
            import warnings

            pair_dim = cols - self.relation_type.embedding_dim
            state_dict[key] = torch.cat((weight[:, :pair_dim], weight[:, pair_dim + 2:]), dim=1)
            warnings.warn(
                f"Migrated legacy {key} by discarding its two reliability columns for Eq. (4). "
                "Relation scores can change. Reinitialize optimizer state for this weight.",
                UserWarning, stacklevel=2,
            )
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def _content_mask(self, token_ids):
        return token_ids.ne(0) & token_ids.ne(self.sot) & token_ids.ne(self.eot)

    def _active_roles(self, token_ids, content):
        # A suffix such as the last piece of "countertop" cannot stand for "top".
        starts = content.clone()
        starts[:, 1:] &= ~content[:, :-1] | self.word_end[token_ids[:, :-1]]
        active = (self.lexicon[token_ids] & starts.unsqueeze(-1)).any(dim=1)
        for length in self._sequence_lengths:
            if token_ids.size(1) < length:
                continue
            windows = token_ids.unfold(1, length, 1)
            matched = (windows.unsqueeze(2) == getattr(self, f"patterns_{length}")).all(dim=-1)
            present = (matched & starts[:, :windows.size(1), None]).any(dim=1)
            active |= (present.unsqueeze(-1) & getattr(self, f"roles_{length}")).any(dim=1)
        return active

    def encode_text(self, tokens, token_ids):
        content = self._content_mask(token_ids)
        active = self._active_roles(token_ids, content)
        projected = self.text_proj(tokens)
        logits = self.text_queries @ projected.transpose(1, 2) * self.attention_scale
        logits = logits.masked_fill(~content[:, None, :], torch.finfo(logits.dtype).min)
        attention = logits.softmax(dim=-1) * content[:, None, :]
        return {"nodes": attention @ projected, "mask": active}

    def _edge_responses(self, nodes, reliability):
        """Reused unchanged for individual candidates and aggregated group prototypes."""
        def pair_input(left, right):
            a, b = nodes[:, left], nodes[:, right]
            return torch.cat((a, b, (a - b).abs(), a * b), dim=-1)

        left, right, types = self.relation_edges.unbind(dim=1)
        relation_inputs = torch.cat((
            pair_input(left, right),
            self.relation_type(types).to(nodes.dtype).expand(len(nodes), -1, -1),
        ), dim=-1)
        relations = self.relation(relation_inputs).squeeze(-1).sigmoid()
        left, right = self.binding_edges.unbind(dim=1)
        bindings = self.binding(pair_input(left, right)).squeeze(-1).sigmoid()
        return {"nodes": nodes, "reliability": reliability, "relations": relations, "bindings": bindings}

    def encode_visual(self, roi_grid):
        if roi_grid.ndim != 4 or roi_grid.shape[-2:] != (16, 8):
            raise ValueError("The paper graph requires real 16x8 RoI features [N,C,16,8].")
        tokens = roi_grid.flatten(2).transpose(1, 2)
        # z^T(Wo+b) = (z^T W)o + z^T b. The bias is constant over positions;
        # pooling raw tokens before the affine projection avoids a 128-token dense projection.
        queries = self.visual_queries @ self.roi_proj.weight
        logits = (queries @ tokens.transpose(1, 2)) * self.attention_scale
        weights = (logits + self.log_priors.to(logits.dtype)).softmax(dim=-1)
        nodes = self.roi_proj(weights @ tokens)
        centroids = weights @ self.centers.to(weights.dtype)
        reliability = self.reliability(torch.cat((nodes, centroids), dim=-1)).squeeze(-1).sigmoid()
        return self._edge_responses(nodes, reliability)

    def prototype_keys_text(self, tokens, token_ids):
        """Project and normalize the mean content embedding for prototype weighting."""
        mask = self._content_mask(token_ids).to(tokens.dtype).unsqueeze(-1)
        mean = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return F.normalize(self.text_proj(mean), dim=-1, eps=1e-6)

    def prototype_keys_visual(self, roi_grid):
        return F.normalize(self.roi_proj(roi_grid.mean(dim=(-2, -1))), dim=-1, eps=1e-6)

    def _text_edge_node_weights(self, active):
        """Average active edge endpoints, sharing global equally between person and action when both are active."""
        counts = active @ self.cue_text_membership.to(active.dtype)
        left, right = self.cue_edge_endpoints.unbind(dim=1)
        enabled = ((counts[:, left] > 0) & (counts[:, right] > 0)).to(active.dtype)
        edge_weights = enabled / enabled.sum(dim=1, keepdim=True).clamp_min(1)
        visual_weights = edge_weights @ self.cue_edge_incidence.to(active.dtype)
        return active * (visual_weights / counts.clamp_min(1))[:, self.map_text_to_visual]

    def _cue(self, graph, weights, projection, *, textual):
        nodes = graph["nodes"]
        weights = weights.to(nodes.dtype)
        mean = (nodes * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        if self.cue_structure_mix < 1.0:
            # An absent person role must not influence the query readout.
            anchor = torch.where(weights[:, :1] > 0, nodes[:, 0], mean) if textual else nodes[:, 0]
            node_cue = F.normalize(projection(torch.cat((anchor, mean), dim=-1)), dim=-1, eps=1e-6)
            if self.cue_structure_mix == 0.0:
                return node_cue

        if textual:
            node_weights = self._text_edge_node_weights(weights)
        else:
            # The query-independent visual cue pools all relation and binding edges,
            # including weak responses. Query-specific masking is applied in score_parts.
            responses = torch.cat((graph["relations"], graph["bindings"]), dim=1).to(nodes.dtype)
            node_weights = (responses @ self.cue_edge_incidence.to(nodes.dtype)) / responses.shape[1]
        edge_mean = torch.bmm(node_weights.unsqueeze(1), nodes).squeeze(1)
        structured = F.normalize(projection(torch.cat((mean, edge_mean), dim=-1)), dim=-1, eps=1e-6)
        if self.cue_structure_mix == 1.0:
            return structured
        return F.normalize(torch.lerp(node_cue, structured, self.cue_structure_mix), dim=-1, eps=1e-6)

    def query_cues(self, graph):
        cue = self._cue(graph, graph["mask"], self.query_projection, textual=True)
        # Without a lexical match, projection biases are not query evidence.
        return cue.masked_fill(~graph["mask"].bool().any(dim=1, keepdim=True), 0.0)

    def visual_cues(self, graph):
        return self._cue(graph, graph["reliability"], self.candidate_projection, textual=False)

    def score_parts(self, query_graph, visual_graph):
        """Eqs. (2)–(5). Return g, relation mean and binding mean for a single query."""
        if query_graph["mask"].shape[0] != 1:
            raise ValueError("score_parts takes one query and any number of visual candidates.")
        return tuple(part[0] for part in self.score_matrix(query_graph, visual_graph))

    def score_matrix(self, query_graph, visual_graph):
        """Evaluate all Q queries against N candidates without a [Q,N,K,D] expansion."""
        active = query_graph["mask"].bool()
        mapped = self.map_text_to_visual.to(active.device)
        text = F.normalize(query_graph["nodes"], dim=-1, eps=1e-6)
        visual = F.normalize(visual_graph["nodes"][:, mapped], dim=-1, eps=1e-6)
        cosines = torch.einsum("qkd,nkd->qnk", text, visual)
        weights = active[:, None, :] * visual_graph["reliability"][:, mapped]
        node_score = (cosines * weights).sum(dim=-1) / (weights.sum(dim=-1) + 1e-6)

        visual_active = torch.cat((active[:, :1] | active[:, 6:7], active[:, 1:6], active[:, 7:8]), dim=1)
        def active_mean(values, edges):
            edges = edges.to(active.device)
            enabled = visual_active[:, edges[:, 0]] & visual_active[:, edges[:, 1]]
            return (enabled.to(values.dtype) @ values.t()) / enabled.sum(dim=1, keepdim=True).clamp_min(1)

        relation = active_mean(visual_graph["relations"], self.relation_edges)
        binding = active_mean(visual_graph["bindings"], self.binding_edges)
        return node_score + self.relation_weight * relation + self.binding_weight * binding, relation, binding

    def score(self, query_graph, visual_graph):
        return self.score_parts(query_graph, visual_graph)[0]

    def prototype_loss(self, query_graph, visual_graph, pids, pid, base_scores):
        """Eq. (9) for one query and its image only. Caller owns the image grouping."""
        positive = pids.eq(pid)
        if not positive.any() or positive.all():
            return None
        # Normalize weights separately for target and confuser groups. Within each
        # group, all roles use the same detached weight for a given candidate.
        groups = torch.stack((positive, ~positive))
        logits = base_scores.detach().float().reshape(1, -1) / self.prototype_temperature
        weights = logits.expand(2, -1).masked_fill(~groups, -torch.inf).softmax(dim=-1)
        nodes = visual_graph["nodes"]
        prototype_nodes = (weights.to(nodes.dtype) @ nodes.flatten(1)).reshape(2, *nodes.shape[1:])
        reliability = visual_graph["reliability"]
        prototypes = self._edge_responses(prototype_nodes, weights.to(reliability.dtype) @ reliability)
        scores, relations, bindings = self.score_parts(query_graph, prototypes)
        return (F.relu(self.margin - scores[0] + scores[1])
                + self.prototype_relation_weight * (1 - relations[0])
                + self.prototype_binding_weight * (1 - bindings[0]))


_EPSILON = 1e-6
_MARGIN = 0.2
_CALIBRATION_TEMPERATURE = 0.07


def mean_query_losses(groups, zero):
    """Average each objective over its own eligible queries in the global batch."""
    means = {name: torch.stack(terms).mean() if terms else zero
             for name, terms in groups.items()}
    world_size = comm.get_world_size()
    if world_size == 1:
        return means

    # All ranks contribute counts in the same order, even when a group is empty.
    local_counts = torch.tensor([len(terms) for terms in groups.values()],
                                device=zero.device, dtype=torch.long)
    global_counts = local_counts.clone()
    dist.all_reduce(global_counts, op=dist.ReduceOp.SUM)
    # DDP averages rank gradients. Weight a local mean by its share of queries
    # times world_size so the resulting gradient weights each query equally.
    rank_weights = (world_size * local_counts) / global_counts.clamp_min(1)
    return {name: mean * weight for (name, mean), weight in zip(means.items(), rank_weights)}


def residual_scores(query_cue, visual_cues, a, temperature=0.1):
    """Return a score per detection, independently for each query–image pair.

    Cue heads supply unit vectors. The shared direction is a detached statistic,
    while the projection of each individual cue remains differentiable. Inputs
    [..., D], [..., N, D], [..., N] support broadcastable leading dimensions.
    """
    if temperature <= 0:
        raise ValueError("The shared-direction temperature must be positive.")
    if visual_cues.ndim < 2 or a.ndim < 1 or query_cue.ndim < 1:
        raise ValueError("Visual cues must have detection and vector dimensions.")
    if a.ndim == 1 and visual_cues.ndim == 2 and query_cue.shape == (1, visual_cues.shape[-1]):
        query_cue = query_cue.squeeze(0)
    if query_cue.shape[-1] != visual_cues.shape[-1] or a.shape[-1] != visual_cues.shape[-2]:
        raise ValueError("Each visual cue needs one score and the same width as the query.")
    batch = torch.broadcast_shapes(query_cue.shape[:-1], visual_cues.shape[:-2], a.shape[:-1])
    dtype = torch.promote_types(torch.float32, visual_cues.dtype)
    candidates = visual_cues.to(dtype).expand(*batch, *visual_cues.shape[-2:])
    query = query_cue.to(dtype).expand(*batch, query_cue.shape[-1])
    a = a.expand(*batch, a.shape[-1])
    if a.shape[-1] <= 1:
        return candidates.new_zeros(a.shape)

    finite = torch.isfinite(candidates).all(dim=-1) & torch.isfinite(a)
    candidates = torch.where(finite.unsqueeze(-1), candidates, 0.0)
    valid_query = torch.isfinite(query).all(dim=-1, keepdim=True)
    query = torch.where(valid_query, query, 0.0)
    with torch.no_grad():
        logits = a.detach().to(dtype).masked_fill(~finite, -torch.inf)
        # Shift before division and handle an empty finite set without NaN.
        maximum = torch.where(finite.any(dim=-1, keepdim=True), logits.amax(dim=-1, keepdim=True), 0.0)
        weights = ((logits - maximum) / temperature).exp()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(_EPSILON)
        mean_cue = (weights.unsqueeze(-1) * candidates).sum(dim=-2)
        direction_norm = torch.linalg.vector_norm(mean_cue, dim=-1, keepdim=True)
        direction = mean_cue / direction_norm.clamp_min(_EPSILON)

    query_residual = query - (query * direction).sum(dim=-1, keepdim=True) * direction
    visual_direction = direction.unsqueeze(-2)
    visual_residual = candidates - (candidates * visual_direction).sum(dim=-1, keepdim=True) * visual_direction
    query_norm = torch.linalg.vector_norm(query_residual, dim=-1, keepdim=True)
    visual_norm = torch.linalg.vector_norm(visual_residual, dim=-1)
    unit_query = query_residual / query_norm.clamp_min(_EPSILON)
    unit_visual = visual_residual / visual_norm.clamp_min(_EPSILON).unsqueeze(-1)
    cosine = (unit_visual * unit_query.unsqueeze(-2)).sum(dim=-1).clamp(-1.0, 1.0)
    valid = (finite & valid_query & (finite.sum(dim=-1, keepdim=True) > 1) & (direction_norm >= _EPSILON)
             & (query_norm >= _EPSILON) & (visual_norm >= _EPSILON))
    return torch.where(valid, cosine, 0.0)


def ranking_scores(sim, graph_scores, query_cue, visual_cues, lambda_g, lambda_r):
    """Eqs. (10)–(13) for all detections of one image, in detection order."""
    dtype = torch.promote_types(torch.float32, sim.dtype)
    a = sim.to(dtype) + lambda_g * graph_scores.to(dtype)
    residual = residual_scores(query_cue, visual_cues, a)
    return a, residual, a + lambda_r * residual


def _responsibilities(states, means, variance, mixture):
    diff = states[:, None, :] - means[None, :, :]
    log_density = -0.5 * (variance.log() + diff.square() / variance).sum(dim=-1)
    return (log_density + mixture.clamp_min(torch.finfo(mixture.dtype).tiny).log()).softmax(dim=1)


@torch.no_grad()
def _confuser_posterior(sim, graph_scores, residual, fused):
    """Fit a diagonal GMM to candidates with finite scores for one query–image pair."""
    signals = torch.stack((sim, graph_scores, residual, fused), dim=-1)
    valid = signals.isfinite().all(dim=1)
    signals = signals[valid]
    if signals.shape[0] < 6:
        return None
    std = signals.std(dim=0, unbiased=False)
    z = torch.where(std >= _EPSILON, (signals - signals.mean(dim=0)) / std.clamp_min(_EPSILON), 0.0)
    base_z = z[:, :3]
    quality = base_z.mean(dim=1)
    conflict = (2.0 / 3.0) * (base_z.amax(dim=1) - base_z.amin(dim=1))
    gap = F.relu(z[:, 3] - z[:, 2])
    states = torch.stack((quality, conflict, gap), dim=-1)
    if not torch.isfinite(states).all():
        return None

    order = torch.argsort(quality - conflict - gap, stable=True)
    quantiles = states.new_tensor([0.15, 0.50, 0.85])
    starts = (quantiles * (states.shape[0] - 1)).long()
    means = states[order[starts]]
    variance = states.var(dim=0, unbiased=False).clamp_min(_EPSILON).expand_as(means)
    mixture = states.new_full((3,), 1.0 / 3.0)
    for _ in range(8):
        resp = _responsibilities(states, means, variance, mixture)
        counts = resp.sum(dim=0).clamp_min(_EPSILON)
        mixture = counts / counts.sum()
        means = (resp[:, :, None] * states[:, None, :]).sum(dim=0) / counts[:, None]
        diff = states[:, None, :] - means[None, :, :]
        variance = ((resp[:, :, None] * diff.square()).sum(dim=0) / counts[:, None]).clamp_min(_EPSILON)
    posterior = _responsibilities(states, means, variance, mixture)
    if not (means.isfinite().all() and variance.isfinite().all()
            and mixture.isfinite().all() and posterior.isfinite().all()):
        return None

    # D participates in the fit. Among non-background components, use mean disagreement C.
    # argmin / argmax choose the smallest raw component index on ties.
    background = means[:, 0].argmin()
    confuser_score = means[:, 1].masked_fill(
        torch.arange(3, device=means.device) == background, -torch.inf
    )
    result = sim.new_full(sim.shape, float("nan"))
    result[valid] = posterior[:, confuser_score.argmax()]
    return result


def ranking_losses(sim, graph_scores, query_cue, visual_cues, positive_mask,
                   lambda_g, lambda_r, calibrate=True, *, supervised_mask=None,
                   has_active_role=None, residual_topk=1, residual_temperature=0.07,
                   calibration_temperature=_CALIBRATION_TEMPERATURE, confuser_beta=1.0):
    """Compute residual supervision and confuser calibration for one query–image pair.

    None marks an ineligible query for that objective's own minibatch average.
    The caller applies loss weights and schedules after averaging eligible queries.
    """
    if residual_temperature <= 0:
        raise ValueError("The residual loss temperature must be positive.")
    if calibration_temperature <= 0 or confuser_beta < 0:
        raise ValueError("Calibration requires a positive temperature and nonnegative confuser weight.")
    losses = {"res": None, "cal": None}
    dtype = torch.promote_types(torch.float32, sim.dtype)
    sim = sim.reshape(-1).to(dtype)
    graph_scores = graph_scores.reshape(-1).to(dtype)
    positive = positive_mask.reshape(-1).bool()
    finite = (sim.isfinite() & graph_scores.isfinite() & visual_cues.isfinite().all(dim=-1))
    # The mask limits target/hard-negative selection to B, not the candidate
    # population used by the shared direction or by the Gaussian mixture.
    supervised = finite if supervised_mask is None else finite & supervised_mask.reshape(-1).bool()
    positive_rows = (supervised & positive).nonzero().flatten()
    negative_rows = (supervised & ~positive).nonzero().flatten()
    if not positive_rows.numel() or not negative_rows.numel() or not torch.isfinite(query_cue).all():
        return losses

    # The full candidate set determines the shared direction. Only known
    # identities are eligible for target and hard-negative supervision.
    a, residual, fused = ranking_scores(sim, graph_scores, query_cue, visual_cues, lambda_g, lambda_r)
    pos = positive_rows[a[positive_rows].detach().argmax()]
    hard_negatives = negative_rows
    if 0 < residual_topk < negative_rows.numel():
        top = a[negative_rows].detach().topk(residual_topk).indices
        hard_negatives = negative_rows[top]
    selected = torch.cat((pos.view(1), hard_negatives))
    losses["res"] = F.cross_entropy(residual[selected] / residual_temperature, pos.new_zeros(()))

    if not calibrate or sim.numel() < 6:
        return losses
    # Eq. (13) supplies the student scores for the calibration objective.
    posterior = _confuser_posterior(sim.masked_fill(~finite, torch.nan), graph_scores, residual, fused)
    if posterior is None:
        return losses

    logits = fused[selected] / calibration_temperature
    p_conf = posterior[hard_negatives]
    weighted_logits = torch.cat((logits[:1], logits[1:] + torch.log1p(confuser_beta * p_conf)))
    rank = F.cross_entropy(weighted_logits, pos.new_zeros(()))
    margin = (p_conf * F.relu(_MARGIN - fused[pos] + fused[hard_negatives])).mean()
    teacher = (residual[selected].detach() / calibration_temperature).softmax(dim=0)
    consistency = F.kl_div(logits.log_softmax(dim=0), teacher, reduction="sum")
    # With no lexical match the zero cue gives a uniform teacher. Keep rank and
    # margin supervision without pulling the fused scores toward a tie.
    if has_active_role is None:
        has_active_role = query_cue.detach().ne(0).any()
    consistency = consistency * has_active_role
    losses["cal"] = 0.05 * rank + 0.05 * margin + 0.1 * consistency
    return losses
