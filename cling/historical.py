"""Graph alignment, candidate comparison and calibration used by historical CLING checkpoints."""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from psd2.utils.simple_tokenizer import SimpleTokenizer

from .method import ROLE_LEXICON, TEXT_ROLES, VISUAL_ROLES, build_cue_projection


_TEXT_ATTRIBUTE_ROLES = 4
_TEXT_RELATION_ROLES = 4
_VISUAL_ATTRIBUTE_ROLES = 8
_VISUAL_RELATION_ROLES = 8
_TRANSPORT_STEPS = 8
_TRANSPORT_EPSILON = 0.07


@dataclass(frozen=True)
class InstanceBoundGraphConfig:
    """Core graph dimensions and the relation coefficient in Eq. (5)."""

    cue_dim: int = 0
    lambda_rel: float = 1.0


class InstanceBoundGraphAlignment(nn.Module):
    """Align query and candidate cue graphs with fixed transport."""

    def __init__(self, text_dim: int, roi_dim: int, cfg: InstanceBoundGraphConfig):
        super().__init__()
        cue_dim = int(cfg.cue_dim) if cfg.cue_dim > 0 else int(text_dim)
        self.graph_dim = cue_dim
        self.text_proj = nn.Linear(text_dim, cue_dim)
        self.roi_proj = nn.Linear(roi_dim, cue_dim)
        self.text_queries_a = nn.Parameter(torch.randn(_TEXT_ATTRIBUTE_ROLES, cue_dim))
        self.text_queries_r = nn.Parameter(torch.randn(_TEXT_RELATION_ROLES, cue_dim))
        self.roi_queries_a = nn.Parameter(torch.randn(_VISUAL_ATTRIBUTE_ROLES, cue_dim))
        self.roi_queries_r = nn.Parameter(torch.randn(_VISUAL_RELATION_ROLES, cue_dim))
        self.sink_iters = _TRANSPORT_STEPS
        self.sink_eps = _TRANSPORT_EPSILON
        self.rel_w = float(cfg.lambda_rel)

    @staticmethod
    def _attend_roles(tokens: torch.Tensor, role_queries: torch.Tensor) -> torch.Tensor:
        """Pool token sequences into learned role representations."""
        if tokens.numel() == 0:
            return tokens
        bsz, _, dim = tokens.shape
        q = role_queries.unsqueeze(0).expand(bsz, -1, -1)
        scale = 1.0 / math.sqrt(dim)
        attn = torch.softmax(torch.matmul(q, tokens.transpose(1, 2)) * scale, dim=-1)
        return torch.matmul(attn, tokens)

    def encode_text_graph(self, text_tokens: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """Encode textual role nodes."""
        tokens = self.text_proj(text_tokens)
        nodes = {
            "a": self._attend_roles(tokens, self.text_queries_a),
            "r": self._attend_roles(tokens, self.text_queries_r),
        }
        return tokens, nodes

    def encode_visual_graph(self, roi_tokens: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """Encode visual role nodes for each RoI."""
        tokens = self.roi_proj(roi_tokens)
        nodes = {
            "a": self._attend_roles(tokens, self.roi_queries_a),
            "r": self._attend_roles(tokens, self.roi_queries_r),
        }
        return tokens, nodes

    @staticmethod
    def _solve_transport(log_kernel: torch.Tensor, steps: int, log_row: torch.Tensor, log_col: torch.Tensor) -> torch.Tensor:
        """Solve the balanced role transport problem."""
        u = torch.zeros_like(log_row)
        v = torch.zeros_like(log_col)
        for _ in range(max(1, steps)):
            u = log_row - torch.logsumexp(log_kernel + v.unsqueeze(0), dim=1)
            v = log_col - torch.logsumexp(log_kernel + u.unsqueeze(1), dim=0)
        return torch.exp(log_kernel + u.unsqueeze(1) + v.unsqueeze(0))

    def _alignment_cost(self, query_roles: torch.Tensor, candidate_roles: torch.Tensor) -> torch.Tensor:
        """Compute transport cost for one query-candidate graph pair."""
        if query_roles.numel() == 0 or candidate_roles.numel() == 0:
            return torch.zeros((), device=query_roles.device, dtype=query_roles.dtype)
        src_n = F.normalize(query_roles, dim=-1).float()
        tgt_n = F.normalize(candidate_roles, dim=-1).float()
        cos = torch.matmul(src_n, tgt_n.t()).clamp(-1.0, 1.0)
        cost = 1.0 - cos
        eps = max(self.sink_eps, 1e-6)
        logK = -cost / eps
        log_row = torch.full((cost.shape[0],), -math.log(cost.shape[0]), device=cost.device, dtype=cost.dtype)
        log_col = torch.full((cost.shape[1],), -math.log(cost.shape[1]), device=cost.device, dtype=cost.dtype)
        P = self._solve_transport(logK, self.sink_iters, log_row, log_col)
        return (P * cost).sum()


    @staticmethod
    def _solve_transport_batch(log_kernel: torch.Tensor, steps: int, log_row: torch.Tensor, log_col: torch.Tensor) -> torch.Tensor:
        """Solve transport for one query and a candidate batch."""
        u = torch.zeros_like(log_row)
        v = torch.zeros_like(log_col)
        for _ in range(max(1, steps)):
            u = log_row - torch.logsumexp(log_kernel + v.unsqueeze(1), dim=2)
            v = log_col - torch.logsumexp(log_kernel + u.unsqueeze(2), dim=1)
        return torch.exp(log_kernel + u.unsqueeze(2) + v.unsqueeze(1))

    def _alignment_cost_many(self, query_roles: torch.Tensor, candidate_roles: torch.Tensor) -> torch.Tensor:
        """Compute transport costs from one query to many candidates."""
        if query_roles.numel() == 0 or candidate_roles.numel() == 0:
            bsz = candidate_roles.shape[0] if candidate_roles.ndim == 3 else 1
            return torch.zeros((bsz,), device=query_roles.device, dtype=query_roles.dtype)
        if candidate_roles.ndim == 2:
            candidate_roles = candidate_roles.unsqueeze(0)
        src_n = F.normalize(query_roles, dim=-1).float()
        tgt_n = F.normalize(candidate_roles, dim=-1).float()
        cos = torch.einsum("mc,bnc->bmn", src_n, tgt_n).clamp(-1.0, 1.0)
        cost = 1.0 - cos
        eps = max(self.sink_eps, 1e-6)
        logK = -cost / eps
        log_row = torch.full(
            (cost.shape[0], cost.shape[1]),
            -math.log(cost.shape[1]),
            device=cost.device,
            dtype=cost.dtype,
        )
        log_col = torch.full(
            (cost.shape[0], cost.shape[2]),
            -math.log(cost.shape[2]),
            device=cost.device,
            dtype=cost.dtype,
        )
        P = self._solve_transport_batch(logK, self.sink_iters, log_row, log_col)
        return (P * cost).sum(dim=(1, 2))

    def alignment_cost_many(self, text_nodes, roi_nodes) -> torch.Tensor:
        """Return instance-bound graph costs for a candidate set."""
        if torch.is_tensor(text_nodes):
            return self._alignment_cost_many(text_nodes, roi_nodes)

        t_a = text_nodes["a"]
        t_r = text_nodes["r"]
        s_a = roi_nodes["a"]
        s_r = roi_nodes["r"]
        cost_a = self._alignment_cost_many(t_a, s_a)
        cost_r = self._alignment_cost_many(t_r, s_r)
        return cost_a + self.rel_w * cost_r

    def alignment_cost(self, text_nodes, roi_nodes) -> torch.Tensor:
        """Return the instance-bound graph cost for one candidate."""
        if torch.is_tensor(text_nodes):
            return self._alignment_cost(text_nodes, roi_nodes)

        t_a = text_nodes["a"]
        t_r = text_nodes["r"]
        s_a = roi_nodes["a"]
        s_r = roi_nodes["r"]
        cost_a = self._alignment_cost(t_a, s_a)
        cost_r = self._alignment_cost(t_r, s_r)
        return cost_a + self.rel_w * cost_r


EDGE_ABOVE = 1
EDGE_WEARING = 2
EDGE_ATTACHED = 3
EDGE_SAME = 4
EDGE_CONTEXT = 5


@dataclass(frozen=True)
class CollectiveComparisonConfig:
    """Core coefficients for Eqs. (5), (6), and (9)."""

    cue_dim: int = 0
    prototype_temperature: float = 0.12
    contrast_margin: float = 0.2
    lambda_cic: float = 0.02
    lambda_e: float = 0.005
    lambda_b: float = 0.005
    lambda_rel: float = 0.25
    lambda_bind: float = 0.25


class TextRoleGraph(nn.Module):
    """Build the activated textual role graph in Eqs. (1)-(4)."""

    SLOT_LEXICON = ROLE_LEXICON

    def __init__(self, text_dim: int, graph_dim: int):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, graph_dim)
        self.slot_queries = nn.Parameter(torch.randn(len(TEXT_ROLES), graph_dim) * 0.02)
        self.slot_embeddings = nn.Parameter(torch.randn(len(TEXT_ROLES), graph_dim) * 0.02)
        tokenizer = SimpleTokenizer()
        for slot_idx, slot in enumerate(TEXT_ROLES):
            token_ids = set()
            for word in self.SLOT_LEXICON.get(slot, ()):
                token_ids.update(tokenizer.encode(word))
            ids = torch.tensor(sorted(token_ids), dtype=torch.long)
            self.register_buffer(f"_slot_ids_{slot_idx}", ids, persistent=False)

        edge_types = torch.zeros((len(TEXT_ROLES), len(TEXT_ROLES)), dtype=torch.long)
        idx = {name: i for i, name in enumerate(TEXT_ROLES)}
        edge_types[idx["head"], idx["upper"]] = EDGE_ABOVE
        edge_types[idx["upper"], idx["lower"]] = EDGE_ABOVE
        edge_types[idx["lower"], idx["shoes"]] = EDGE_ABOVE
        edge_types[idx["person"], idx["upper"]] = EDGE_WEARING
        edge_types[idx["person"], idx["lower"]] = EDGE_WEARING
        edge_types[idx["person"], idx["head"]] = EDGE_WEARING
        edge_types[idx["bag"], idx["upper"]] = EDGE_ATTACHED
        edge_types[idx["bag"], idx["person"]] = EDGE_ATTACHED
        core = ("head", "upper", "lower", "shoes", "bag")
        for left in core:
            for right in core:
                if left != right and edge_types[idx[left], idx[right]] == 0:
                    edge_types[idx[left], idx[right]] = EDGE_SAME
        edge_types[idx["context"], idx["person"]] = EDGE_CONTEXT
        self.register_buffer("edge_types", edge_types, persistent=False)

    def _slot_mask(self, text_ids: torch.Tensor, slot_idx: int, content_mask: torch.Tensor):
        ids = getattr(self, f"_slot_ids_{slot_idx}")
        if ids.numel() == 0:
            return torch.zeros_like(content_mask)
        ids = ids.to(device=text_ids.device)
        mask = (text_ids.unsqueeze(-1) == ids.view(1, 1, -1)).any(dim=-1)
        return mask & content_mask

    def forward(self, text_tokens: torch.Tensor, text_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        tokens = self.text_proj(text_tokens)
        content_mask = text_ids.ne(0)
        if content_mask.shape[1] > 0:
            content_mask[:, 0] = False
        eot = text_ids.argmax(dim=-1)
        for row, pos in enumerate(eot):
            content_mask[row, pos] = False

        content_f = content_mask.to(dtype=tokens.dtype)
        global_node = (tokens * content_f.unsqueeze(-1)).sum(dim=1) / content_f.sum(dim=1, keepdim=True).clamp(min=1.0)

        nodes = []
        masks = []
        scale = 1.0 / math.sqrt(tokens.shape[-1])
        for slot_idx, slot in enumerate(TEXT_ROLES):
            lex_mask = self._slot_mask(text_ids, slot_idx, content_mask)
            if slot == "person":
                lex_mask = lex_mask | content_mask
            lex_f = lex_mask.to(dtype=tokens.dtype)
            valid = lex_mask.any(dim=1)
            query = self.slot_queries[slot_idx].view(1, 1, -1)
            logits = (tokens * query).sum(dim=-1) * scale
            logits = logits.masked_fill(~lex_mask, -1e4)
            attn = torch.softmax(logits, dim=-1).unsqueeze(-1)
            pooled = (attn * tokens).sum(dim=1)
            mean_pooled = (tokens * lex_f.unsqueeze(-1)).sum(dim=1) / lex_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            node = 0.5 * pooled + 0.5 * mean_pooled + self.slot_embeddings[slot_idx]
            node = torch.where(valid.view(-1, 1), node, global_node + self.slot_embeddings[slot_idx])
            nodes.append(node)
            masks.append(valid)

        nodes = torch.stack(nodes, dim=1)
        slot_mask = torch.stack(masks, dim=1).to(dtype=tokens.dtype)
        person_idx = TEXT_ROLES.index("person")
        slot_mask[:, person_idx] = 1.0
        edge_mask = (slot_mask[:, :, None] > 0) & (slot_mask[:, None, :] > 0) & (self.edge_types.to(text_ids.device) > 0)
        return {
            "nodes": nodes,
            "mask": slot_mask,
            "edge_types": self.edge_types.to(text_ids.device),
            "edge_mask": edge_mask,
        }


class VisualRoleGraph(nn.Module):
    """Pool RoI tokens into the visual role graph in Eq. (1)."""

    def __init__(self, roi_dim: int, graph_dim: int, prior_strength: float = 1.0):
        super().__init__()
        self.roi_proj = nn.Linear(roi_dim, graph_dim)
        self.slot_queries = nn.Parameter(torch.randn(len(VISUAL_ROLES), graph_dim) * 0.02)
        self.slot_embeddings = nn.Parameter(torch.randn(len(VISUAL_ROLES), graph_dim) * 0.02)
        self.prior_strength = float(prior_strength)
        self.reliability = nn.Sequential(
            nn.Linear(graph_dim, graph_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(graph_dim // 2, 1),
        )

    @staticmethod
    def _infer_hw(num_tokens: int) -> Tuple[int, int]:
        h = int(math.sqrt(num_tokens))
        while h > 1 and num_tokens % h != 0:
            h -= 1
        return h, max(1, num_tokens // h)

    @staticmethod
    def _gauss(x: torch.Tensor, center: float, sigma: float):
        return torch.exp(-((x - center) ** 2) / (2.0 * sigma * sigma))

    def _spatial_priors(self, num_tokens: int, device, dtype):
        h, w = self._infer_hw(num_tokens)
        y = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype)
        x = torch.linspace(0.0, 1.0, w, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        border = torch.maximum(
            torch.maximum(0.0 + 0 * xx, 1.0 - torch.minimum(xx, 1.0 - xx) * 4.0),
            1.0 - torch.minimum(yy, 1.0 - yy) * 4.0,
        ).clamp(min=0.0)
        side = torch.maximum(self._gauss(xx, 0.12, 0.18), self._gauss(xx, 0.88, 0.18))
        priors = [
            torch.ones_like(yy),
            self._gauss(yy, 0.12, 0.18),
            self._gauss(yy, 0.36, 0.20) * self._gauss(xx, 0.50, 0.42),
            self._gauss(yy, 0.66, 0.20) * self._gauss(xx, 0.50, 0.42),
            self._gauss(yy, 0.92, 0.12),
            self._gauss(yy, 0.42, 0.26) * side,
            border + 0.05,
        ]
        priors = torch.stack([p.flatten()[:num_tokens] for p in priors], dim=0)
        return priors / priors.sum(dim=1, keepdim=True).clamp(min=1e-6)

    def forward(self, roi_tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        tokens = self.roi_proj(roi_tokens)
        priors = self._spatial_priors(tokens.shape[1], tokens.device, tokens.dtype)
        scale = 1.0 / math.sqrt(tokens.shape[-1])
        queries = self.slot_queries.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        logits = torch.matmul(queries, tokens.transpose(1, 2)) * scale
        logits = logits + self.prior_strength * priors.clamp(min=1e-6).log().unsqueeze(0)
        attn = torch.softmax(logits, dim=-1)
        nodes = torch.matmul(attn, tokens) + self.slot_embeddings.unsqueeze(0)
        reliability = torch.sigmoid(self.reliability(nodes)).squeeze(-1)
        return {"nodes": nodes, "reliability": reliability, "attn": attn}


class InstanceBoundScoringFunction(nn.Module):
    """Evaluate reliable candidate score g in Eq. (5)."""

    def __init__(self, graph_dim: int, node_w: float, relation_w: float, binding_w: float):
        super().__init__()
        self.node_w = float(node_w)
        self.relation_w = float(relation_w)
        self.binding_w = float(binding_w)
        self.binding_mlp = nn.Sequential(
            nn.Linear(graph_dim * 4, graph_dim),
            nn.ReLU(inplace=True),
            nn.Linear(graph_dim, 1),
        )
        slot_map = {
            "person": "global",
            "head": "head",
            "upper": "upper",
            "lower": "lower",
            "shoes": "shoes",
            "bag": "bag",
            "action": "global",
            "context": "context",
        }
        mapping = [VISUAL_ROLES.index(slot_map[name]) for name in TEXT_ROLES]
        self.register_buffer("slot_to_visual", torch.tensor(mapping, dtype=torch.long), persistent=False)
        above = torch.zeros((len(VISUAL_ROLES), len(VISUAL_ROLES)), dtype=torch.float32)
        vi = {name: i for i, name in enumerate(VISUAL_ROLES)}
        above[vi["head"], vi["upper"]] = 1.0
        above[vi["upper"], vi["lower"]] = 1.0
        above[vi["lower"], vi["shoes"]] = 1.0
        self.register_buffer("above_prior", above, persistent=False)

    def _binding_matrix(self, visual_nodes: torch.Tensor) -> torch.Tensor:
        bsz, num_slots, dim = visual_nodes.shape
        left = visual_nodes[:, :, None, :].expand(bsz, num_slots, num_slots, dim)
        right = visual_nodes[:, None, :, :].expand(bsz, num_slots, num_slots, dim)
        pair = torch.cat([left, right, (left - right).abs(), left * right], dim=-1)
        return torch.sigmoid(self.binding_mlp(pair).squeeze(-1))

    def score_candidates(self, text_graph: Dict[str, torch.Tensor], visual_graph: Dict[str, torch.Tensor]):
        """Score one query graph against a candidate graph set."""
        text_nodes = text_graph["nodes"]
        text_mask = text_graph["mask"].to(dtype=text_nodes.dtype)
        edge_types = text_graph["edge_types"]
        edge_mask = text_graph["edge_mask"]
        if text_nodes.ndim == 3:
            text_nodes = text_nodes[0]
        if text_mask.ndim == 2:
            text_mask = text_mask[0]
        if edge_mask.ndim == 3:
            edge_mask = edge_mask[0]

        visual_nodes = visual_graph["nodes"]
        reliability = visual_graph["reliability"].to(dtype=visual_nodes.dtype)
        mapped = self.slot_to_visual.to(device=visual_nodes.device)
        cand_nodes = visual_nodes[:, mapped]
        cand_rel = reliability[:, mapped]
        node_cos = F.cosine_similarity(cand_nodes, text_nodes.unsqueeze(0), dim=-1)
        node_weight = text_mask.unsqueeze(0) * cand_rel
        denom = node_weight.sum(dim=1).clamp(min=1e-6)
        node_score = (node_cos * node_weight).sum(dim=1) / denom

        binding = self._binding_matrix(visual_nodes)
        rel_scores: List[torch.Tensor] = []
        bind_scores: List[torch.Tensor] = []
        active_edges = edge_mask.nonzero(as_tuple=False)
        for src, dst in active_edges:
            e_type = int(edge_types[src, dst].item())
            vi = int(mapped[src].item())
            vj = int(mapped[dst].item())
            if e_type == EDGE_ABOVE:
                rel = self.above_prior.to(visual_nodes.device)[vi, vj].expand(visual_nodes.shape[0])
            elif e_type == EDGE_CONTEXT:
                rel = 1.0 - binding[:, vi, vj]
            else:
                rel = binding[:, vi, vj]
            rel_scores.append(rel)
            if e_type == EDGE_SAME:
                bind_scores.append(binding[:, vi, vj])

        if rel_scores:
            relation_score = torch.stack(rel_scores, dim=1).mean(dim=1)
        else:
            relation_score = visual_nodes.new_zeros((visual_nodes.shape[0],))
        if bind_scores:
            binding_score = torch.stack(bind_scores, dim=1).mean(dim=1)
        else:
            binding_score = relation_score
        rel_weight = edge_mask.float().mean().clamp(min=0.0, max=1.0)
        avg_rel = (node_weight.sum(dim=1) / text_mask.sum().clamp(min=1.0)).clamp(max=1.0)
        confidence = (0.4 * avg_rel + 0.3 * relation_score.clamp(min=0.0) + 0.3 * binding_score.clamp(min=0.0)).clamp(0.0, 1.0)
        reliable_score = (
            self.node_w * node_score
            + self.relation_w * rel_weight * relation_score
            + self.binding_w * rel_weight * binding_score
        )
        return {
            "g": reliable_score,
            "confidence": confidence,
            "s_node": node_score,
            "s_rel": relation_score,
            "s_bind": binding_score,
        }


class CollectiveCandidateComparison(nn.Module):
    """Contrast target and same-image confuser prototypes."""

    def __init__(self, text_dim: int, roi_dim: int, cfg: CollectiveComparisonConfig):
        super().__init__()
        graph_dim = int(cfg.cue_dim) if cfg.cue_dim > 0 else int(text_dim)
        self.cfg = cfg
        self.graph_dim = graph_dim
        self.text_graph = TextRoleGraph(text_dim, graph_dim)
        self.visual_graph = VisualRoleGraph(roi_dim, graph_dim, prior_strength=1.0)
        self.instance_bound_scoring = InstanceBoundScoringFunction(
            graph_dim,
            node_w=1.0,
            relation_w=cfg.lambda_rel,
            binding_w=cfg.lambda_bind,
        )

    def encode_text_graph(self, text_tokens: torch.Tensor, text_ids: torch.Tensor):
        """Construct the structured query representation G_t."""
        return self.text_graph(text_tokens, text_ids)

    def encode_candidate_graphs(self, roi_tokens: torch.Tensor):
        """Construct candidate graph representations G_v."""
        return self.visual_graph(roi_tokens)

    def reliable_candidate_scores(self, text_graph: Dict[str, torch.Tensor], visual_graph: Dict[str, torch.Tensor]):
        """Apply the instance-bound scoring function S."""
        return self.instance_bound_scoring.score_candidates(text_graph, visual_graph)

    def collective_contrastive_loss(
        self,
        query_tokens: torch.Tensor,
        query_token_ids: torch.Tensor,
        query_identities: torch.Tensor,
        candidate_tokens: torch.Tensor,
        candidate_identities: torch.Tensor,
        baseline_scores: torch.Tensor,
    ):
        """Compute collective target-confuser loss L_cic."""
        zero = candidate_tokens.new_tensor(0.0)
        if query_tokens.numel() == 0 or candidate_tokens.numel() == 0:
            return {"loss_cic": zero, "loss_cic_relation": zero, "loss_cic_binding": zero}

        text_graph = self.encode_text_graph(query_tokens, query_token_ids)
        visual_graph = self.encode_candidate_graphs(candidate_tokens)
        margin = float(self.cfg.contrast_margin)
        tau = max(float(self.cfg.prototype_temperature), 1e-4)

        total_rank = zero
        total_edge = zero
        total_binding = zero
        total_tasks = 0

        for q_idx, pid in enumerate(query_identities):
            target_idx = (candidate_identities == pid).nonzero().squeeze(1)
            if target_idx.numel() < 1:
                continue
            confuser_idx = (candidate_identities != pid).nonzero().squeeze(1)
            if confuser_idx.numel() == 0:
                continue

            target_w = torch.softmax((baseline_scores[q_idx, target_idx] - baseline_scores[q_idx, target_idx].max()) / tau, dim=0)
            confuser_w = torch.softmax((baseline_scores[q_idx, confuser_idx] - baseline_scores[q_idx, confuser_idx].max()) / tau, dim=0)
            target_w_nodes = target_w.to(dtype=visual_graph["nodes"].dtype)
            confuser_w_nodes = confuser_w.to(dtype=visual_graph["nodes"].dtype)
            target_w_rel = target_w.to(dtype=visual_graph["reliability"].dtype)
            confuser_w_rel = confuser_w.to(dtype=visual_graph["reliability"].dtype)

            q_graph = {
                "nodes": text_graph["nodes"][q_idx],
                "mask": text_graph["mask"][q_idx],
                "edge_types": text_graph["edge_types"],
                "edge_mask": text_graph["edge_mask"][q_idx],
            }
            # Continuous evidence prototypes replace discrete hard-negative truncation.
            target_prototype = {
                "nodes": (visual_graph["nodes"][target_idx] * target_w_nodes.view(-1, 1, 1)).sum(dim=0, keepdim=True),
                "reliability": (
                    visual_graph["reliability"][target_idx] * target_w_rel.view(-1, 1)
                ).sum(dim=0, keepdim=True),
            }
            confuser_prototype = {
                "nodes": (visual_graph["nodes"][confuser_idx] * confuser_w_nodes.view(-1, 1, 1)).sum(dim=0, keepdim=True),
                "reliability": (
                    visual_graph["reliability"][confuser_idx] * confuser_w_rel.view(-1, 1)
                ).sum(dim=0, keepdim=True),
            }
            target_out = self.reliable_candidate_scores(q_graph, target_prototype)
            confuser_out = self.reliable_candidate_scores(q_graph, confuser_prototype)
            target_score = target_out["g"].view(-1)[0]
            confuser_score = confuser_out["g"].view(-1)[0]
            total_rank = total_rank + F.relu(margin - target_score + confuser_score)
            total_edge = total_edge + (1.0 - target_out["s_rel"].view(-1)[0]).clamp(min=0.0)
            total_binding = total_binding + (1.0 - target_out["s_bind"].view(-1)[0]).clamp(min=0.0)
            total_tasks += 1

        if total_tasks == 0:
            return {"loss_cic": zero, "loss_cic_relation": zero, "loss_cic_binding": zero}

        scale = 1.0 / float(total_tasks)
        losses = {
            "loss_cic": total_rank * scale * float(self.cfg.lambda_cic),
            "loss_cic_relation": total_edge * scale * float(self.cfg.lambda_e),
            "loss_cic_binding": total_binding * scale * float(self.cfg.lambda_b),
        }
        return losses


_ORTHOGONALITY_WEIGHT = 0.005


@dataclass(frozen=True)
class SharedCueSuppressionConfig:
    """Core coefficients for shared-direction removal and L_res."""

    cue_dim: int = 512
    topk_confusers: int = 16
    residual_temperature: float = 0.07
    lambda_res: float = 0.05
    candidate_temperature: float = 0.1


class SharedCueSuppression(nn.Module):
    """Remove the dominant shared-cue direction before target ranking."""

    def __init__(self, text_dim: int, roi_dim: int, graph_dim: int, cfg: SharedCueSuppressionConfig):
        super().__init__()
        self.cfg = cfg
        dim = int(cfg.cue_dim)
        graph_dim = int(graph_dim)
        input_dim = graph_dim * 2
        self.query_projection = self._build_projection(input_dim, dim)
        self.candidate_projection = self._build_projection(input_dim, dim)

    _build_projection = staticmethod(build_cue_projection)

    @staticmethod
    def _pool_structured_graph(nodes: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Pool attribute and relation nodes into one cue vector."""
        pooled_a = nodes["a"].mean(dim=1)
        pooled_r = nodes["r"].mean(dim=1)
        return torch.cat([pooled_a, pooled_r], dim=-1)

    def project_query_cues(self, text_nodes: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Project G_t into the shared cue space."""
        evidence = self.query_projection(self._pool_structured_graph(text_nodes))
        return F.normalize(evidence, dim=-1)

    def project_candidate_cues(self, roi_nodes: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Project candidate graphs G_v into the shared cue space."""
        evidence = self.candidate_projection(self._pool_structured_graph(roi_nodes))
        return F.normalize(evidence, dim=-1)

    @staticmethod
    def estimate_shared_direction(
        candidate_evidence: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        tau: float = 0.1,
    ) -> torch.Tensor:
        """Estimate the detached rank-1 direction u_q in Eq. (10)."""
        if weights is None or weights.numel() != candidate_evidence.shape[0]:
            common = candidate_evidence.mean(dim=0, keepdim=True)
        else:
            temp = max(float(tau), 1e-6)
            alpha = torch.softmax(weights.float().view(-1) / temp, dim=0).view(-1, 1)
            common = (alpha * candidate_evidence).sum(dim=0, keepdim=True)
        common = F.normalize(common, dim=-1, eps=1e-6)
        return common.detach()

    @staticmethod
    def remove_shared_direction(x: torch.Tensor, shared_direction: torch.Tensor) -> torch.Tensor:
        """Apply the residual projection R_q in Eq. (11)."""
        shared = (x * shared_direction).sum(dim=-1, keepdim=True) * shared_direction
        return F.normalize(x - shared, dim=-1, eps=1e-6)

    def residual_scores(
        self,
        query_cue: torch.Tensor,
        candidate_cues: torch.Tensor,
        pre_residual_scores: Optional[torch.Tensor] = None,
    ):
        """Compute residual target scores r_q,j."""
        shared_direction = self.estimate_shared_direction(
            candidate_cues,
            weights=pre_residual_scores,
            tau=float(self.cfg.candidate_temperature),
        )
        text_res = self.remove_shared_direction(query_cue.view(1, -1), shared_direction)
        cand_res = self.remove_shared_direction(candidate_cues, shared_direction)
        scores = torch.matmul(cand_res, text_res.view(-1))
        orth = torch.cat(
            [
                (cand_res * shared_direction).sum(dim=-1).abs(),
                (text_res * shared_direction).sum(dim=-1).abs(),
            ],
            dim=0,
        ).mean()
        return scores, orth

    def residual_ranking_loss(
        self,
        text_nodes: Dict[str, torch.Tensor],
        text_pids: torch.Tensor,
        text_img_ids: torch.Tensor,
        roi_nodes: Dict[str, torch.Tensor],
        roi_ids: torch.Tensor,
        roi_img_ids: torch.Tensor,
        base_scores: Optional[torch.Tensor] = None,
        sim_scores: Optional[torch.Tensor] = None,
        graph_scores: Optional[torch.Tensor] = None,
        student_scores: Optional[torch.Tensor] = None,
        calibration: Optional[nn.Module] = None,
        calibration_scale: float = 1.0,
        loss_scale: float = 1.0,
    ):
        zero = roi_ids.new_tensor(0.0, dtype=torch.float32)
        if text_pids.numel() == 0 or roi_ids.numel() == 0:
            return {
                "loss_res": zero,
                "loss_res_orth": zero,
                "loss_cal_rank": zero,
                "loss_cal_margin": zero,
                "loss_cal_consistency": zero,
            }

        text_evidence = self.project_query_cues(text_nodes)
        roi_evidence = self.project_candidate_cues(roi_nodes)
        if base_scores is None:
            base_scores = torch.matmul(text_evidence, roi_evidence.t())
        if student_scores is None:
            student_scores = base_scores

        topk_neg = int(calibration.cfg.topk_confusers) if calibration is not None else int(self.cfg.topk_confusers)
        tau = max(float(self.cfg.residual_temperature), 1e-6)
        total_rank = roi_evidence.new_tensor(0.0)
        total_orth = roi_evidence.new_tensor(0.0)
        total_tasks = 0
        total_confuser_calibration_rank = roi_evidence.new_tensor(0.0)
        total_confuser_calibration_conf = roi_evidence.new_tensor(0.0)
        total_confuser_calibration_cons = roi_evidence.new_tensor(0.0)
        total_confuser_calibration_tasks = 0

        for q_idx in range(text_pids.numel()):
            pid = text_pids[q_idx]
            img_id = text_img_ids[q_idx]

            pos_idx = ((roi_ids == pid) & (roi_img_ids == img_id)).nonzero().squeeze(1)
            if pos_idx.numel() == 0:
                pos_idx = (roi_ids == pid).nonzero().squeeze(1)
            if pos_idx.numel() == 0:
                continue
            if pos_idx.numel() > 1:
                pos_scores = base_scores[q_idx, pos_idx]
                pos_idx = pos_idx[pos_scores.argmax()].view(1)
            else:
                pos_idx = pos_idx[:1]

            neg_idx = ((roi_ids != pid) & (roi_img_ids == img_id)).nonzero().squeeze(1)
            if neg_idx.numel() == 0:
                neg_idx = (roi_ids != pid).nonzero().squeeze(1)
            if neg_idx.numel() == 0:
                continue
            if topk_neg > 0:
                k = min(topk_neg, neg_idx.numel())
                neg_scores = base_scores[q_idx, neg_idx]
                neg_idx = neg_idx[torch.topk(neg_scores, k=k, largest=True).indices]

            cand_idx = torch.cat([pos_idx, neg_idx], dim=0)
            cand_student_scores = student_scores[q_idx, cand_idx]
            scores, orth = self.residual_scores(
                text_evidence[q_idx],
                roi_evidence[cand_idx],
                pre_residual_scores=cand_student_scores.detach(),
            )
            logits = scores.view(1, -1) / tau
            target = torch.zeros((1,), device=logits.device, dtype=torch.long)
            total_rank = total_rank + F.cross_entropy(logits, target)
            total_orth = total_orth + orth
            if (
                calibration is not None
                and sim_scores is not None
                and graph_scores is not None
                and student_scores is not None
                and cand_idx.numel() >= int(calibration.cfg.minimum_candidates)
            ):
                cand_sim = sim_scores[q_idx, cand_idx]
                cand_graph = graph_scores[q_idx, cand_idx]
                cand_student = student_scores[q_idx, cand_idx]
                with torch.no_grad():
                    post = calibration.candidate_state_posteriors(
                        sim_scores=cand_sim.detach(),
                        graph_scores=cand_graph.detach(),
                        residual_scores=scores.detach(),
                        fused_scores=cand_student.detach(),
                    )
                if post is not None:
                    g_losses = calibration.calibration_losses(
                        fused_scores=cand_student,
                        residual_scores=scores.detach(),
                        p_conf=post["p_conf"].detach(),
                    )
                    total_confuser_calibration_rank = total_confuser_calibration_rank + g_losses["loss_cal_rank"]
                    total_confuser_calibration_conf = total_confuser_calibration_conf + g_losses["loss_cal_margin"]
                    total_confuser_calibration_cons = total_confuser_calibration_cons + g_losses["loss_cal_consistency"]
                    total_confuser_calibration_tasks += 1
            total_tasks += 1

        if total_tasks == 0:
            zero = roi_evidence.new_tensor(0.0)
            return {
                "loss_res": zero,
                "loss_res_orth": zero,
                "loss_cal_rank": zero,
                "loss_cal_margin": zero,
                "loss_cal_consistency": zero,
            }

        scale = float(loss_scale)
        losses = {
            "loss_res": total_rank / float(total_tasks) * float(self.cfg.lambda_res) * scale,
            "loss_res_orth": total_orth / float(total_tasks) * _ORTHOGONALITY_WEIGHT * scale,
        }
        if total_confuser_calibration_tasks > 0:
            gscale = float(calibration_scale)
            losses["loss_cal_rank"] = total_confuser_calibration_rank / float(total_confuser_calibration_tasks) * gscale
            losses["loss_cal_margin"] = total_confuser_calibration_conf / float(total_confuser_calibration_tasks) * gscale
            losses["loss_cal_consistency"] = total_confuser_calibration_cons / float(total_confuser_calibration_tasks) * gscale
        else:
            zero = roi_evidence.new_tensor(0.0)
            losses["loss_cal_rank"] = zero
            losses["loss_cal_margin"] = zero
            losses["loss_cal_consistency"] = zero
        return losses

    def rank_candidates(self, text_evidence: torch.Tensor, roi_evidence: torch.Tensor):
        """Return r_q,j for inference."""
        if roi_evidence.numel() == 0:
            return roi_evidence.new_zeros((0,))
        scores, _ = self.residual_scores(
            F.normalize(text_evidence.view(-1), dim=0),
            F.normalize(roi_evidence, dim=-1),
        )
        return scores


_GAUSSIAN_COMPONENTS = 3
_MIXTURE_STEPS = 8
_NUMERICAL_EPSILON = 1e-6
_SCORE_WEIGHT = 1.0
_CONFLICT_WEIGHT = 0.5
_GAP_WEIGHT = 0.5
_MAX_CONFUSER_WEIGHT = 2.0


@dataclass(frozen=True)
class ConfuserAwareCalibrationConfig:
    """Core coefficients for the three terms in L_cal."""

    topk_confusers: int = 16
    minimum_candidates: int = 6
    lambda_rank: float = 0.05
    lambda_margin: float = 0.05
    lambda_consistency: float = 0.1
    calibration_temperature: float = 0.07
    calibration_margin: float = 0.2
    beta: float = 1.0
    distillation_temperature: float = 0.2
    residual_teacher_weight: float = 0.2
    confuser_teacher_weight: float = 0.2


class ConfuserAwareCalibration(nn.Module):
    """Fit candidate states and penalize high-posterior confusers."""

    def __init__(self, cfg: ConfuserAwareCalibrationConfig):
        super().__init__()
        self.cfg = cfg

    def _query_zscore(self, x: torch.Tensor) -> torch.Tensor:
        """Apply query-wise score normalization."""
        eps = _NUMERICAL_EPSILON
        x = x.float().view(-1)
        std = x.std(unbiased=False)
        if (not torch.isfinite(std)) or float(std.item()) < eps:
            return torch.zeros_like(x)
        return (x - x.mean()) / (std + eps)

    def build_candidate_states(
        self,
        sim_scores: torch.Tensor,
        graph_scores: torch.Tensor,
        residual_scores: torch.Tensor,
        fused_scores: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Build x_q,j from normalized scores, disagreement, and gap."""
        min_candidates = int(self.cfg.minimum_candidates)
        if sim_scores.numel() < min_candidates:
            return None
        if (
            (not torch.isfinite(sim_scores).all())
            or (not torch.isfinite(graph_scores).all())
            or (not torch.isfinite(residual_scores).all())
            or (not torch.isfinite(fused_scores).all())
        ):
            return None

        zs = self._query_zscore(sim_scores)
        zg = self._query_zscore(graph_scores)
        zr = self._query_zscore(residual_scores)
        zm = self._query_zscore(fused_scores)

        denom = max(3.0 * abs(_SCORE_WEIGHT), _NUMERICAL_EPSILON)

        quality = (
            _SCORE_WEIGHT * zs
            + _SCORE_WEIGHT * zg
            + _SCORE_WEIGHT * zr
        ) / denom

        conflict = (
            torch.abs(zs - zg)
            + torch.abs(zs - zr)
            + torch.abs(zg - zr)
        ) / 3.0

        residual_gap = F.relu(zm - zr)
        return torch.stack([quality, conflict, residual_gap], dim=1)

    @torch.no_grad()
    def fit_candidate_state_mixture(self, X: torch.Tensor):
        """Fit the fixed three-component diagonal Gaussian mixture."""
        if X is None or X.numel() == 0:
            return None, None

        X = X.float()
        if (X.ndim != 2) or (not torch.isfinite(X).all()):
            return None, None
        N, _ = X.shape
        K = _GAUSSIAN_COMPONENTS
        eps = _NUMERICAL_EPSILON

        if N < max(K, int(self.cfg.minimum_candidates)):
            return None, None

        seed = (
            X[:, 0]
            - _CONFLICT_WEIGHT * X[:, 1]
            - _GAP_WEIGHT * X[:, 2]
        )
        order = torch.argsort(seed)
        quantiles = torch.linspace(0.15, 0.85, steps=K, device=X.device)
        init_idx = (quantiles * (N - 1)).long().clamp(0, N - 1)
        mu = X[order[init_idx]].clone()

        var = X.var(dim=0, unbiased=False, keepdim=True).repeat(K, 1).clamp_min(eps)
        pi = X.new_full((K,), 1.0 / float(K))

        for _ in range(_MIXTURE_STEPS):
            diff = X[:, None, :] - mu[None, :, :]
            log_prob = -0.5 * (
                torch.log(var[None, :, :] + eps)
                + diff.pow(2) / (var[None, :, :] + eps)
            ).sum(dim=-1)
            log_prob = log_prob + torch.log(pi[None, :] + eps)
            gamma = torch.softmax(log_prob, dim=1)

            Nk = gamma.sum(dim=0).clamp_min(eps)
            pi = Nk / float(N)
            mu = (gamma.t() @ X) / Nk[:, None]

            diff = X[:, None, :] - mu[None, :, :]
            var = (gamma[:, :, None] * diff.pow(2)).sum(dim=0) / Nk[:, None]
            var = var.clamp_min(eps)

        diff = X[:, None, :] - mu[None, :, :]
        log_prob = -0.5 * (
            torch.log(var[None, :, :] + eps)
            + diff.pow(2) / (var[None, :, :] + eps)
        ).sum(dim=-1)
        log_prob = log_prob + torch.log(pi[None, :] + eps)
        posterior = torch.softmax(log_prob, dim=1)
        if not torch.isfinite(posterior).all():
            return None, None
        return posterior, mu

    def identify_candidate_states(self, mu: torch.Tensor):
        """Identify target-like, confuser-like, and background-like states."""
        if mu is None or mu.numel() == 0:
            return None, None, None
        q = mu[:, 0]
        c = mu[:, 1]
        d = mu[:, 2]

        owner_score = q - _CONFLICT_WEIGHT * c - _GAP_WEIGHT * d
        owner_idx = int(torch.argmax(owner_score).item())

        bg_idx = int(torch.argmin(q).item())

        conf_score = q + _CONFLICT_WEIGHT * c + _GAP_WEIGHT * d
        conf_score = conf_score.clone()
        conf_score[owner_idx] = -float("inf")
        conf_idx = int(torch.argmax(conf_score).item())
        if conf_idx == bg_idx and mu.shape[0] >= 3:
            rest = [i for i in range(mu.shape[0]) if i != owner_idx and i != bg_idx]
            if len(rest) > 0:
                conf_idx = int(rest[0])

        return owner_idx, conf_idx, bg_idx

    @torch.no_grad()
    def candidate_state_posteriors(
        self,
        sim_scores: torch.Tensor,
        graph_scores: torch.Tensor,
        residual_scores: torch.Tensor,
        fused_scores: torch.Tensor,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Return detached target/confuser/background posteriors."""
        X = self.build_candidate_states(sim_scores, graph_scores, residual_scores, fused_scores)
        if X is None:
            return None

        post, mu = self.fit_candidate_state_mixture(X)
        if post is None or mu is None:
            return None

        owner_idx, conf_idx, bg_idx = self.identify_candidate_states(mu)
        if owner_idx is None or conf_idx is None or bg_idx is None:
            return None
        return {
            "p_owner": post[:, owner_idx],
            "p_conf": post[:, conf_idx],
            "p_bg": post[:, bg_idx],
            "mu": mu,
        }

    def calibration_losses(
        self,
        fused_scores: torch.Tensor,
        residual_scores: torch.Tensor,
        p_conf: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute the rank, margin, and consistency terms in Eq. (14)."""
        zero = fused_scores.new_tensor(0.0)
        if (
            fused_scores.numel() < 2
            or residual_scores.numel() != fused_scores.numel()
            or p_conf.numel() != fused_scores.numel()
            or (not torch.isfinite(fused_scores).all())
            or (not torch.isfinite(residual_scores).all())
            or (not torch.isfinite(p_conf).all())
        ):
            return {
                "loss_cal_rank": zero,
                "loss_cal_margin": zero,
                "loss_cal_consistency": zero,
            }

        tau = max(float(self.cfg.calibration_temperature), 1e-6)
        pos = fused_scores[0:1]
        neg = fused_scores[1:]
        neg_conf = p_conf[1:].detach()
        neg_w = 1.0 + float(self.cfg.beta) * neg_conf
        neg_w = neg_w.clamp(1.0, _MAX_CONFUSER_WEIGHT)

        exp_pos = torch.exp(pos / tau)
        exp_neg = torch.exp(neg / tau)
        denom = exp_pos + torch.sum(neg_w * exp_neg)
        loss_rank = -torch.log(exp_pos / (denom + _NUMERICAL_EPSILON)).mean()

        margin = float(self.cfg.calibration_margin)
        loss_conf = (neg_conf * F.relu(margin + neg - pos.detach())).mean()

        td = max(float(self.cfg.distillation_temperature), 1e-6)
        teacher = (
            fused_scores.detach()
            + float(self.cfg.residual_teacher_weight) * residual_scores.detach()
            - float(self.cfg.confuser_teacher_weight) * p_conf.detach()
        )
        p_teacher = F.softmax(teacher / td, dim=0)
        log_p_student = F.log_softmax(fused_scores / td, dim=0)
        loss_cons = F.kl_div(log_p_student, p_teacher, reduction="sum") * (td ** 2)

        return {
            "loss_cal_rank": loss_rank * float(self.cfg.lambda_rank),
            "loss_cal_margin": loss_conf * float(self.cfg.lambda_margin),
            "loss_cal_consistency": loss_cons * float(self.cfg.lambda_consistency),
        }
