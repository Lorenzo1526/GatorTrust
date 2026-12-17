from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import asdict, dataclass

import torch

from ..core.graphs import canonical, intersection, lookup
from ..core.io import atomic_save, content_hash, load_tensors
from ..evidence.estimator import (
    build_candidates,
    incident_mean,
    private_view,
    selection_and_margin,
)
from .assays import EVIDENCE_SCHEMAS


@dataclass(frozen=True)
class PairedEvidenceConfig:
    teacher_count: int = 3
    views: int = 12
    hidden_dropout: float = 0.1
    k_select: int = 10
    k_pool: int | None = None
    prior_mass: float = 1.0
    seed: int = 1
    chunk_size: int = 256
    norm_epsilon: float = 1e-8

    def __post_init__(self):
        if min(self.views, self.k_select, self.chunk_size) < 1:
            raise ValueError("views, k_select and chunk_size must be positive")
        if (
            not 0 <= self.hidden_dropout < 1
            or not math.isfinite(self.norm_epsilon)
            or self.norm_epsilon <= 0
        ):
            raise ValueError("Invalid dropout or epsilon")
        if self.k_pool is not None and self.k_pool < 1:
            raise ValueError("k_pool must be positive")
        if self.teacher_count < 2 or not math.isfinite(self.prior_mass) or self.prior_mass <= 0:
            raise ValueError(
                "At least two distinct teachers and positive finite prior_mass required"
            )


def state_order(assays):
    return [format(bits, f"0{assays}b") for bits in reversed(range(1 << assays))]


@dataclass
class PairedEvidenceCache:
    """Joint neighborhood evidence across assays, teachers and perturbations.

    selections[T,B,E,M] retains whole joint graphs. valid[T,E,M] requires
    eligibility in every view of that teacher. Missing is excluded from joint counts.
    """

    edges: torch.Tensor
    source_flags: torch.Tensor
    selections: torch.Tensor
    valid: torch.Tensor
    alpha: torch.Tensor
    provenance: dict

    def payload(self):
        return {
            "edges": self.edges,
            "source_flags": self.source_flags,
            "selections": self.selections,
            "valid": self.valid,
            "alpha": self.alpha,
            "provenance": self.provenance,
        }

    def fingerprint(self):
        return content_hash(self.payload())

    def coverage(self):
        """Count distinct eligible pairs, with joint eligibility required in the same teacher."""
        per_assay = self.valid.any(dim=0).sum(dim=0).tolist()
        return {
            "candidate_pairs": self.edges.shape[1],
            "eligible_pairs_by_assay": dict(zip(self.provenance["modalities"], per_assay)),
            "jointly_eligible_pairs": int(self.valid.all(dim=-1).any(dim=0).sum()),
        }

    def validate(self, inputs=None, teacher_hashes=None):
        cfg = PairedEvidenceConfig(**self.provenance["config"])
        n = self.provenance["n_spots"]
        t, b, e, m = self.selections.shape
        if (
            m not in EVIDENCE_SCHEMAS
            or len(self.provenance["modalities"]) != m
            or (t, b) != (cfg.teacher_count, cfg.views)
        ):
            raise ValueError("Paired scenario shape/config mismatch")
        if self.edges.dtype != torch.long or self.edges.shape != (2, e):
            raise ValueError("Invalid canonical edge shape/dtype")
        if e and (self.edges.min() < 0 or self.edges.max() >= n):
            raise ValueError("Evidence edge outside input")
        if not torch.equal(self.edges, canonical(self.edges, n)):
            raise ValueError("Evidence pairs must be sorted canonical unique IDs")
        if self.selections.dtype != torch.bool or self.valid.dtype != torch.bool:
            raise ValueError("Scenario selections and validity must be boolean")
        if self.valid.shape != (t, e, m) or self.alpha.shape != (t, e, 1 << m):
            raise ValueError("Invalid validity/posterior shape")
        if self.source_flags.shape != (e,) or self.source_flags.dtype != torch.long:
            raise ValueError("Invalid source flags")
        constant = self.provenance.get("constant_visible_assays_by_teacher")
        if constant is not None:
            names = self.provenance["modalities"]
            if len(constant) != t:
                raise ValueError("Constant visible panel metadata must cover each teacher")
            for ti, assays in enumerate(constant):
                for name in assays:
                    col = names.index(name)
                    if self.valid[ti, :, col].any() or self.selections[ti, :, :, col].any():
                        raise ValueError("Constant visible panel has recorded molecular evidence")
                    if ti == 0 and (self.source_flags & (1 << (m + col + 1))).any():
                        raise ValueError("Constant visible panel proposed cosine candidates")
        if not torch.isfinite(self.alpha).all() or (self.alpha <= 0).any():
            raise ValueError("Nonpositive/nonfinite posterior")
        counts = joint_counts(self.selections, self.valid)
        expected = counts.to(self.alpha.dtype) + cfg.prior_mass / (1 << m)
        if not torch.allclose(expected, self.alpha, atol=1e-6, rtol=1e-6):
            raise ValueError("Joint posterior disagrees with saved paired scenarios")
        hashes = self.provenance["teacher_hashes"]
        if len(hashes) != t or len(set(hashes)) != t:
            raise ValueError("Teacher weights must be distinct and ordered")
        if self.provenance.get("state_order") != state_order(m):
            raise ValueError("Unexpected joint-state ordering")
        if teacher_hashes is not None and hashes != list(teacher_hashes):
            raise ValueError("Teacher/cache provenance mismatch")
        if inputs is not None:
            inputs.validate()
            if (
                inputs.fingerprint() != self.provenance["input_hash"]
                or list(inputs.modalities) != self.provenance["modalities"]
                or inputs.n != n
            ):
                raise ValueError("Paired evidence/input mismatch")
            for graph in [inputs.graph_sp, *inputs.graph_mol.values()]:
                lookup(self.edges, graph.cpu(), n)
        return self

    def save(self, path):
        self.validate()
        payload = self.payload()
        atomic_save(
            {
                "schema": EVIDENCE_SCHEMAS[self.selections.shape[-1]],
                "payload": payload,
                "sha256": content_hash(payload),
            },
            path,
        )

    @classmethod
    def load(cls, path, inputs=None, teacher_hashes=None):
        data = load_tensors(path)
        if data.get("schema") not in EVIDENCE_SCHEMAS.values():
            raise ValueError("Unknown joint evidence cache schema")
        if content_hash(data["payload"]) != data["sha256"]:
            raise ValueError("Paired cache checksum mismatch")
        cache = cls(**data["payload"])
        if data["schema"] != EVIDENCE_SCHEMAS.get(cache.selections.shape[-1]):
            raise ValueError("Evidence schema and assay count disagree")
        return cache.validate(inputs, teacher_hashes)

    def statistics(self):
        """Mixture moments, NOT pooled iid counts or biological confidence.

        Channels are joint followed by one marginal per modality. Marginal
        support includes shared selections. Unavailable estimates are NaN.
        Variance is the equal-weight mixture variance, in squared probability units.
        """
        alpha = self.alpha.float()
        mass = alpha.sum(-1, keepdim=True)
        means = alpha / mass
        variances = means * (1 - means) / (mass + 1)
        joint_valid = self.valid.all(-1)

        def mixture(mu, var, mask):
            count = mask.sum(0).clamp_min(1)
            mean = (mu * mask).sum(0) / count
            within = (var * mask).sum(0) / count
            between = (((mu - mean) ** 2) * mask).sum(0) / count
            eligible = mask.any(0)
            return (
                mean.masked_fill(~eligible, torch.nan),
                within.masked_fill(~eligible, torch.nan),
                between.masked_fill(~eligible, torch.nan),
                eligible,
            )

        j, jw, jb, jv = mixture(means[..., 0], variances[..., 0], joint_valid)
        support, within, between, available = [j], [jw], [jb], [jv]
        exclusive = [torch.zeros_like(j)]
        counts = self.selections.sum(1).float()
        prior = self.provenance["config"]["prior_mass"]
        views = self.selections.shape[1]
        assays = self.selections.shape[-1]
        for col in range(assays):
            # Half of the symmetric joint prior mass selects this assay.
            mu = (counts[..., col] + prior / 2) / (views + prior)
            var = mu * (1 - mu) / (views + prior + 1)
            mean, wi, be, av = mixture(mu, var, self.valid[..., col])
            only_this = (1 << assays) - 1 - (1 << (assays - col - 1))
            ex, _, _, _ = mixture(means[..., only_this], variances[..., only_this], joint_valid)
            support.append(mean)
            within.append(wi)
            between.append(be)
            available.append(av)
            exclusive.append(ex)
        within, between = torch.stack(within, 1), torch.stack(between, 1)
        joint_mean = (means * joint_valid[..., None]).sum(0) / joint_valid.sum(0).clamp_min(1)[
            :, None
        ]
        return {
            "support": torch.stack(support, 1),
            "exclusive": torch.stack(exclusive, 1),
            "within": within,
            "between": between,
            "variance": within + between,
            "available": torch.stack(available, 1),
            "joint_mean": joint_mean.masked_fill(~joint_valid.any(0)[:, None], torch.nan),
        }

    def spot_summaries(self, inputs, stats=None):
        stats = stats or self.statistics()
        summaries = []
        # Summary columns follow the cache's named assay axis, including on replay.
        names = self.provenance.get("modalities", inputs.graph_mol)
        assay_graphs = [inputs.graph_mol[m] for m in names]
        shared = getattr(inputs, "graph_cons", None)
        if shared is None:
            shared = intersection(assay_graphs, inputs.n)
        for col, graph in enumerate([shared, *assay_graphs]):
            pairs = canonical(graph.cpu(), inputs.n)
            ids = lookup(self.edges, pairs, inputs.n)
            available = stats["available"][ids, col]
            values = []
            for key in ("support", "exclusive", "within", "between"):
                edge_value = stats[key][ids, col]
                if key in ("within", "between"):
                    edge_value = edge_value.clamp_min(0).sqrt()
                eligible = stats["available"][ids, 0] if key == "exclusive" else available
                mean, mask = incident_mean(pairs, edge_value, eligible, inputs.n)
                values.append(mean)
            uncertainty = (stats["within"][:, col] + stats["between"][:, col]).clamp_min(0).sqrt()
            values.append(incident_mean(pairs, uncertainty[ids], available, inputs.n)[0])
            values.append(mask.float())
            joint_mean, joint_mask = incident_mean(
                pairs, stats["support"][ids, 0], stats["available"][ids, 0], inputs.n
            )
            values.append(joint_mean)
            others = [i for i in range(1, len(assay_graphs) + 1) if i != col]
            other = stats["support"][ids][:, others].mean(1)
            other_valid = stats["available"][ids][:, others].all(1)
            values.append(
                incident_mean(
                    pairs, (stats["support"][ids, col] - other), available & other_valid, inputs.n
                )[0]
            )
            values.append(joint_mask.float())
            values.append(incident_mean(pairs, other, other_valid, inputs.n)[1].float())
            summaries.append(torch.stack(values, 1))
        return torch.stack(summaries, 1)  # N x (M+1) x 10, including availability masks


def joint_counts(selections, valid):
    # First assay is the most significant bit; all selected has index zero.
    assays = selections.shape[-1]
    bits = selections[..., 0].long()
    for col in range(1, assays):
        bits = 2 * bits + selections[..., col]
    states = (1 << assays) - 1 - bits
    # Tally each observed view once, even when five assays yield 32 bins.
    indices = states.transpose(1, 2)
    counts = states.new_zeros((*valid.shape[:2], 1 << assays))
    counts.scatter_add_(-1, indices, states.new_ones(()).expand_as(indices))
    return counts.mul_(valid.all(-1)[..., None])


@torch.no_grad()
def estimate_paired_evidence(teachers, inputs, config=PairedEvidenceConfig(), device="cpu"):
    cpu = inputs.to("cpu").validate()
    assays = len(cpu.modalities)
    if assays not in EVIDENCE_SCHEMAS or len(teachers) != config.teacher_count:
        raise ValueError("Expected 2 to 5 assays and the configured teacher count")
    from .molecular_teacher import TEACHER_KIND, MolecularTeacher

    if not all(isinstance(t, MolecularTeacher) for t in teachers):
        raise ValueError("Expected molecular teachers")
    hashes = [content_hash(t.state_dict()) for t in teachers]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Teacher ensemble contains duplicate weights")
    for teacher in teachers:
        if tuple(teacher.modality_names) != cpu.modalities or teacher.modality_dims != cpu.dims:
            raise ValueError("Teacher/input modality contract mismatch")
    # Forward passes may run on CUDA; sparse deterministic top-k bookkeeping
    # runs on CPU just as in the original estimator. Caller modes/RNG unchanged.
    model = deepcopy(teachers[0]).to(device).eval().requires_grad_(False)
    local = cpu.to(device)
    constant = [t.constant_visible_assays(cpu) for t in teachers]
    deterministic = {
        m: private_view(model, local, m) for m in cpu.modalities if m not in constant[0]
    }
    edges, flags = build_candidates(cpu, deterministic, config, skip_cosine=constant[0])
    selections = torch.zeros(
        (len(teachers), config.views, edges.shape[1], assays), dtype=torch.bool
    )
    valid = torch.ones((len(teachers), edges.shape[1], assays), dtype=torch.bool)
    # Disjoint dropout streams also for nonstandard, very long ranking schedules.
    assay_stride = max(100_000, config.views)
    teacher_stride = max(1_000_000, assays * assay_stride)
    view_seeds = []
    for ti, teacher in enumerate(teachers):
        model.load_state_dict(teacher.state_dict(), strict=True)
        seeds_t = []
        for col, name in enumerate(cpu.modalities):
            seeds_m = [
                config.seed + teacher_stride * ti + assay_stride * col + bi
                for bi in range(config.views)
            ]
            seeds_t.append(seeds_m)
            if name in constant[ti]:
                # Biases and spot-wise dropout can distinguish identical input rows spuriously.
                valid[ti, :, col] = False
                continue
            hidden = private_view(model, local, name)
            _, _, eligible = selection_and_margin(
                hidden, edges, cpu.n, config.k_select, config.norm_epsilon
            )
            valid[ti, :, col] &= torch.from_numpy(eligible)
            for bi, view_seed in enumerate(seeds_m):
                hidden = private_view(model, local, name, config.hidden_dropout, view_seed)
                selected, _, eligible = selection_and_margin(
                    hidden, edges, cpu.n, config.k_select, config.norm_epsilon
                )
                selections[ti, bi, :, col] = torch.from_numpy(selected)
                valid[ti, :, col] &= torch.from_numpy(eligible)
        view_seeds.append(seeds_t)
    alpha = joint_counts(selections, valid).float() + config.prior_mass / (1 << assays)
    provenance = {
        "model_name": "GatorTrust",
        "input_hash": cpu.fingerprint(),
        "n_spots": cpu.n,
        "modalities": list(cpu.modalities),
        "teacher_hashes": hashes,
        "config": asdict(config),
        "state_order": state_order(assays),
        "view_seeds": view_seeds,
        "forward_device": str(device),
        "selection_device": "cpu",
        "torch_version": str(torch.__version__),
        "semantics": "OR-top-k recurrence in conditional molecular-kernel embeddings",
        "teacher_kind": TEACHER_KIND,
    }
    if any(constant):
        provenance["constant_visible_assays_by_teacher"] = constant
    return PairedEvidenceCache(edges, flags, selections, valid, alpha, provenance).validate(
        cpu, hashes
    )
