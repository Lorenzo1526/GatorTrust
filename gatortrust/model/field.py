"""Spatial latent field with uncertainty-weighted observation fusion."""

import math
import warnings
from dataclasses import dataclass
from numbers import Integral

import torch
import torch.nn.functional as F
from torch import nn

from ..core.io import atomic_save, content_hash, load_tensors
from .assays import FIELD_KINDS, resolve_field_kind
from .molecular_teacher import TEACHER_KIND, donor_geometry
from .router import empirical_cvar


@dataclass
class FieldInputs:
    x: dict
    coords: torch.Tensor
    graph_sp: torch.Tensor
    graph_mol: dict
    spot_ids: tuple
    dataset_id: str
    feature_ids: dict | None = None

    @property
    def n(self):
        return len(self.spot_ids)

    @property
    def dims(self):
        return {m: v.shape[1] for m, v in self.x.items()}

    @property
    def modalities(self):
        return tuple(self.x)

    def validate(self):
        if len(self.x) not in FIELD_KINDS:
            raise ValueError("Expected 2 to 5 aligned assays")
        if self.x.keys() != self.graph_mol.keys():
            raise ValueError("Expected one molecular graph for each named assay")
        if self.n < 3 or len(set(self.spot_ids)) != self.n or self.coords.shape != (self.n, 2):
            raise ValueError("Invalid spot identifiers or coordinates")
        if (
            self.coords.is_complex()
            or self.coords.dtype == torch.bool
            or not torch.isfinite(self.coords).all()
        ):
            raise ValueError("Coordinates must be finite real numbers")
        if self.feature_ids is not None and self.feature_ids.keys() != self.x.keys():
            raise ValueError("Feature IDs must be provided for each assay")
        for name, x in self.x.items():
            if not name or "." in name or x.ndim != 2 or x.shape[0] != self.n or x.shape[1] < 3:
                raise ValueError("Invalid assay name or shape")
            if (
                not x.is_floating_point()
                or not torch.isfinite(x).all()
                or x.device != self.coords.device
            ):
                raise ValueError("Invalid feature values or device")
            if self.feature_ids is not None:
                ids = self.feature_ids[name]
                if (
                    isinstance(ids, str)
                    or len(ids) != x.shape[1]
                    or not all(isinstance(i, str) and i for i in ids)
                    or len(set(ids)) != len(ids)
                ):
                    raise ValueError(f"Expected one unique feature ID per column for {name}")
        for graph in [self.graph_sp, *self.graph_mol.values()]:
            if (
                graph.dtype != torch.long
                or graph.ndim != 2
                or graph.shape[0] != 2
                or graph.device != self.coords.device
            ):
                raise ValueError("Expected COO graph on input device")
            if graph.numel() and (
                graph.min() < 0 or graph.max() >= self.n or (graph[0] == graph[1]).any()
            ):
                raise ValueError("Invalid edge endpoints")
        return self

    def payload(self):
        # NumPy identifiers are common in external matrices. Store plain scalars
        # so that the bundle round-trips through the weights-only reader.
        spot_ids = []
        for value in self.spot_ids:
            if isinstance(value, str):
                value = str(value)
            elif isinstance(value, Integral) and not isinstance(value, bool):
                value = int(value)
            spot_ids.append(value)
        payload = {
            "x": {str(m): x for m, x in self.x.items()},
            "coords": self.coords,
            "graph_sp": self.graph_sp,
            "graph_mol": {str(m): self.graph_mol[m] for m in self.modalities},
            "spot_ids": spot_ids,
            "dataset_id": str(self.dataset_id)
            if isinstance(self.dataset_id, str)
            else self.dataset_id,
        }
        if self.feature_ids is not None:
            payload["feature_ids"] = {
                str(m): [str(i) for i in self.feature_ids[m]] for m in self.modalities
            }
        return payload

    def fingerprint(self):
        return content_hash(self.payload())

    def to(self, device):
        return FieldInputs(
            {m: v.to(device) for m, v in self.x.items()},
            self.coords.to(device),
            self.graph_sp.to(device),
            {m: g.to(device) for m, g in self.graph_mol.items()},
            self.spot_ids,
            self.dataset_id,
            self.feature_ids,
        )

    @classmethod
    def from_bundle(cls, bundle):
        return cls(
            bundle.x,
            bundle.coords,
            bundle.graph_sp,
            bundle.graph_mol,
            tuple(bundle.spot_ids),
            bundle.dataset_id,
            getattr(bundle, "feature_ids", None),
        ).validate()

    def save(self, path):
        data = self.validate().to("cpu").payload()
        atomic_save(
            {"schema": "GatorTrust-input", "payload": data, "sha256": content_hash(data)},
            path,
        )

    @classmethod
    def load(cls, path):
        obj = load_tensors(path)
        if obj.get("schema") != "GatorTrust-input" or obj["sha256"] != content_hash(obj["payload"]):
            raise ValueError("Invalid input bundle")
        p = obj["payload"]
        return cls(
            p["x"],
            p["coords"],
            p["graph_sp"],
            p["graph_mol"],
            tuple(p["spot_ids"]),
            p["dataset_id"],
            p.get("feature_ids"),
        ).validate()


def _relative_kernel(delta, source_dtype):
    if source_dtype in (torch.float16, torch.bfloat16, torch.float32):
        # Retain single-precision arithmetic for well-resolved original inputs.
        squared = delta.float().square().sum(-1)
        if ((squared >= torch.finfo(torch.float32).tiny) | (delta == 0).all(-1)).all():
            median = squared.median(1, keepdim=True).values
            ratio = squared / torch.where(median > 0, median, 1.0)
            ratio = torch.where((median == 0) & (squared > 0), 12.0, ratio)
            return (-ratio.clamp_max(12)).exp()
    distance = torch.hypot(delta[..., 0], delta[..., 1])
    median = distance.median(1, keepdim=True).values
    ratio = distance / torch.where(median > 0, median, 1.0)
    ratio = ratio.clamp_max(math.sqrt(12.0)).square()
    ratio = torch.where((median == 0) & (distance > 0), 12.0, ratio)
    return (-ratio).exp()


def spatial_stencil(inputs, cache, count, scenarios, support_offset=0.1):
    """Normalize teacher-supported physical neighbors, including a neutral fallback for missing evidence."""
    # Candidate edge IDs and posterior summaries reside on CPU, even when
    # users construct the model directly from a CUDA input bundle.
    coords = inputs.coords.cpu()
    nb, offsets = donor_geometry(coords, count)
    src = torch.arange(inputs.n)[:, None].expand_as(nb)
    low = torch.minimum(src, nb)
    high = torch.maximum(src, nb)
    keys = cache.edges[0] * inputs.n + cache.edges[1]
    spatial = _relative_kernel(offsets, coords.dtype)
    teachers, views = cache.selections.shape[:2]
    if not 2 <= scenarios <= teachers * views:
        raise ValueError("Invalid scenario count")
    if keys.numel() == 0:
        base = F.normalize(spatial, p=1, dim=-1).float()
        m = len(inputs.modalities)
        return (
            nb,
            base[:, None, :].expand(-1, m, -1),
            base[:, None, None, :].expand(-1, m, scenarios, -1),
        )
    wanted = low * inputs.n + high
    idx = torch.searchsorted(keys, wanted).clamp_max(len(keys) - 1)
    exists = keys[idx] == wanted
    stats = cache.statistics()
    mean = stats["support"][idx, 1:]
    mean = torch.where(exists[..., None] & stats["available"][idx, 1:], mean, 0.5)
    order = torch.arange(teachers * views).reshape(teachers, views).T.flatten()
    sampled = order[torch.linspace(0, len(order) - 1, scenarios).round().long()]
    obs = cache.selections.flatten(0, 1)[sampled][:, idx].float()
    valid = cache.valid[sampled // views][:, idx] & exists[None, ..., None]
    obs = torch.where(valid, obs, 0.5)
    # Shapes N,M,K and N,M,S,K. Normalize each spot, assay and view separately.
    mean_w = (spatial[..., None] * (support_offset + mean)).permute(0, 2, 1)
    view_w = (spatial[None, ..., None] * (support_offset + obs)).permute(1, 3, 0, 2)
    return nb, F.normalize(mean_w, p=1, dim=-1).float(), F.normalize(view_w, p=1, dim=-1).float()


class PrecisionFusion(nn.Module):
    """Balance assay precision and upper-tail neighborhood disagreement."""

    def __init__(self, alpha, strength):
        super().__init__()
        if not 0 < alpha < 1 or not math.isfinite(strength) or strength <= 0:
            raise ValueError("Invalid risk configuration")
        self.alpha, self.strength = alpha, strength

    def forward(self, logits, matrices=None, gain=1.0):
        if logits.ndim != 2 or logits.shape[1] not in FIELD_KINDS:
            raise ValueError("Expected a matrix of precision logits for 2 to 5 assays")
        prior = logits.softmax(-1)
        zero = torch.zeros_like(logits[:, 0])
        if not math.isfinite(gain) or gain < 0:
            raise ValueError("Risk gain must be finite and nonnegative")
        if matrices is None or gain == 0:
            return prior, {"cvar": zero}
        n, m = logits.shape
        if (
            matrices.ndim != 4
            or matrices.shape[0] != n
            or matrices.shape[1] < 1
            or matrices.shape[2:] != (m, m)
        ):
            raise ValueError("Expected one M-by-M risk matrix per spot and scenario")
        return self._solve(logits, matrices, gain)

    def _solve(self, logits, matrices, gain):
        """Minimize upper-tail disagreement plus KL to the precision prior."""
        log_prior = logits.log_softmax(-1)
        scale = gain * self.strength
        tail = matrices.size(1) * (1 - self.alpha)
        last = math.ceil(tail) - 1

        def evaluate(scores):
            log_w = scores.log_softmax(-1)
            w = log_w.exp()
            qw = torch.einsum("nsij,nj->nsi", matrices, w)
            losses = (qw * w[:, None]).sum(-1).clamp_min(0)
            risk, order, _ = empirical_cvar(losses, self.alpha)
            objective = (w * (log_w - log_prior)).sum(-1) + scale * risk
            return w, risk, objective, losses, qw, order

        scores = logits
        for _ in range(3):
            _, _, best, losses, qw, order = evaluate(scores)
            cutoff = losses.gather(1, order[:, last : last + 1])
            above, tied = losses > cutoff, losses == cutoff
            fraction = (tail - above.sum(1, keepdim=True).to(qw.dtype)) / tied.sum(1, keepdim=True)
            mass = (above + tied * fraction) / tail
            grad = 2 * (qw * mass[..., None]).sum(1)
            grad = grad - grad.mean(-1, keepdim=True)
            direction = logits - scale * grad.clamp(-8, 8) - scores
            accepted = scores
            for step in (0.5, 0.25, 0.125):
                candidate = scores + step * direction
                with torch.no_grad():
                    _, _, value, _, _, _ = evaluate(candidate)
                    improves = value < best
                    best = torch.where(improves, value, best)
                accepted = torch.where(improves[:, None], candidate, accepted)
            scores = accepted
        w, risk, _, _, _, _ = evaluate(scores)
        return w, {"cvar": risk}


class _PairedPrecisionFusion(PrecisionFusion):
    """Optimize the log odds that determine the weights of two assays."""

    def _solve(self, logits, matrices, gain):
        if logits.shape[1] != 2:
            raise ValueError("Paired fusion requires exactly two assays")
        # The upper-tail quadratic is piecewise differentiable. Optimize a single
        # log odds with bounded steps toward the risk-adjusted precision ratio.
        gap = logits[:, 0] - logits[:, 1]
        u = gap
        for _ in range(3):
            w = u.sigmoid()
            q0 = matrices[..., 0, 0] * w[:, None] + matrices[..., 0, 1] * (1 - w[:, None])
            q1 = matrices[..., 1, 0] * w[:, None] + matrices[..., 1, 1] * (1 - w[:, None])
            _, order, mass = empirical_cvar(w[:, None] * q0 + (1 - w[:, None]) * q1, self.alpha)
            deriv = 2 * ((q0 - q1).gather(1, order) * mass).sum(1)
            u = 0.5 * u + 0.5 * (gap - gain * self.strength * deriv.clamp(-8, 8))
        w = torch.stack((u.sigmoid(), (-u).sigmoid()), 1)
        values = torch.einsum("ni,nsij,nj->ns", w, matrices, w).clamp_min(0)
        return w, {"cvar": empirical_cvar(values, self.alpha)[0]}


class GatorTrust(nn.Module):
    model_name = "GatorTrust"

    def __init__(
        self,
        inputs,
        cache,
        hidden_dim=64,
        neighbors=8,
        risk_scenarios=12,
        risk_alpha=0.75,
        risk_strength=0.25,
        student_kind="auto",
        support_offset=0.1,
    ):
        super().__init__()
        if hidden_dim < 2 or neighbors < 1:
            raise ValueError("Expected at least two latent coordinates and one neighbor")
        if cache.provenance.get("teacher_kind") != TEACHER_KIND:
            raise ValueError("Independent molecular teachers required")
        cache.validate(inputs)
        self.evidence_coverage = cache.coverage()
        if self.evidence_coverage["jointly_eligible_pairs"] == 0:
            missing = [
                m for m, n in self.evidence_coverage["eligible_pairs_by_assay"].items() if n == 0
            ]
            detail = (
                " Assays without eligible pairs: " + ", ".join(missing) + "." if missing else ""
            )
            k = cache.provenance["config"]["k_select"]
            if k >= inputs.n - 1:
                detail += f" With {inputs.n} spots, k_select={k} must be at most {inputs.n - 2} for a rank cutoff."
            warnings.warn(
                "No jointly eligible neighbor pairs."
                + detail
                + " Check k_select and visible feature variation before interpreting risk scores.",
                UserWarning,
                stacklevel=2,
            )
        self.input_hash, self.evidence_hash = inputs.fingerprint(), cache.fingerprint()
        self.modality_names = inputs.modalities
        self.student_kind = resolve_field_kind(len(self.modality_names), student_kind)
        if not math.isfinite(support_offset) or support_offset <= 0:
            raise ValueError("Expected a finite positive support offset")
        self.support_offset = support_offset
        self._requested_neighbors = neighbors
        self.encoders = nn.ModuleDict()
        self.precisions = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        for m, d in inputs.dims.items():
            self.encoders[m] = nn.Sequential(
                nn.Linear(d, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.precisions[m] = nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 2),
            )
            self.decoders[m] = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, d)
            )
        fusion = _PairedPrecisionFusion if len(self.modality_names) == 2 else PrecisionFusion
        self.risk_router = fusion(risk_alpha, risk_strength)
        nb, mean, views = spatial_stencil(inputs, cache, neighbors, risk_scenarios, support_offset)
        for name, t in [
            ("neighbors", nb),
            ("mean_weights", mean),
            ("view_weights", views),
        ]:
            self.register_buffer(name, t, persistent=False)
        # Keep the intact inputs only until calibration on the chosen device.
        # A direct caller may supply a masked batch on the first forward pass.
        self._intact_profiles = {m: x.detach().clone() for m, x in inputs.x.items()}
        self.register_buffer("risk_reference_scale", torch.tensor(0.0))
        self.register_buffer("_risk_matrices", None, persistent=False)
        self.register_load_state_dict_post_hook(self._clear_loaded_risk)

    @staticmethod
    def _clear_loaded_risk(module, incompatible_keys):
        # A frozen risk estimate is valid only for the parameters that produced it.
        module._risk_matrices = None
        if module.risk_reference_scale.item() > 0:
            module._intact_profiles = None

    @property
    def forward_options(self):
        """Settings needed to reconstruct inference on this or a different section."""
        return dict(
            hidden_dim=self.encoders[self.modality_names[0]][0].out_features,
            neighbors=self._requested_neighbors,
            support_offset=self.support_offset,
            risk_scenarios=self.view_weights.shape[2],
            risk_alpha=self.risk_router.alpha,
            risk_strength=self.risk_router.strength,
        )

    def _local_terms(self, features, compute_gram):
        if features.keys() != self.encoders.keys():
            raise ValueError(f"Expected the assays used to train this field: {self.modality_names}")
        values = []
        precisions = []
        deviations = []
        for i, m in enumerate(self.modality_names):
            encoder = self.encoders[m]
            x = features[m]
            if x.shape != (self.neighbors.shape[0], encoder[0].in_features):
                raise ValueError(f"Unexpected spot or feature count for {m}")
            h = encoder(x.to(dtype=encoder[0].weight.dtype))
            surrounding = h[self.neighbors]
            mu = (self.mean_weights[:, i, None] @ surrounding).squeeze(1)
            residual = h - mu
            log_precision, retention = self.precisions[m](
                torch.cat([h, residual.square()], 1)
            ).chunk(2, 1)
            smooth = retention.sigmoid()
            values.append(h - smooth * residual)
            precisions.append(log_precision)
            if compute_gram:
                with torch.no_grad():
                    local = self.view_weights[:, i] @ surrounding.detach()
                    deviations.append(
                        (local - local.mean(1, keepdim=True)) * smooth.detach()[:, None]
                    )
        stack = torch.stack(values, 1)
        logits = torch.cat(precisions, 1)
        gram = None
        if deviations:
            delta = torch.stack(deviations, 2)
            gram = (delta @ delta.transpose(-1, -2)) / delta.shape[-1]
        return stack, logits, gram

    @torch.no_grad()
    def initialize_reference(self):
        """Fix the positive displacement scale using the intact training profiles once."""
        if self._intact_profiles is None:
            if self.risk_reference_scale.item() <= 0:
                raise ValueError("Missing intact training profiles for scale initialization")
            return
        intact = {m: x.to(self.neighbors.device) for m, x in self._intact_profiles.items()}
        _, _, gram = self._local_terms(intact, compute_gram=True)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean((1, 2))
        positive = scale[scale > 1e-12]
        self.risk_reference_scale.copy_(
            positive.median() if positive.numel() else scale.new_tensor(1.0)
        )
        self._intact_profiles = None

    def forward(self, features, refresh_risk=True):
        self.initialize_reference()
        stack, logits, gram = self._local_terms(
            features, compute_gram=refresh_risk or self._risk_matrices is None
        )
        if gram is not None:
            self._risk_matrices = gram
        matrices = self._risk_matrices / self.risk_reference_scale
        gates, risk = self.risk_router(logits, matrices)
        z = (stack * gates[..., None]).sum(1)
        return {
            "z": z,
            "gates": gates,
            "risk": risk,
            "base_logits": logits,
            "fusion_stack": stack,
            "reconstructions": {m: self.decoders[m](z) for m in self.modality_names},
        }
