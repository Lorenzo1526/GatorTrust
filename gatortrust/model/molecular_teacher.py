"""Independent per-assay molecular prediction teacher for GatorTrust."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch import nn

from ..core.io import atomic_save, content_hash, load_tensors
from .assays import SUPPORTED_ASSAY_COUNTS

TEACHER_KIND = "anchored-molecular-kernel"


def _metric_coordinates(coords):
    if coords.is_floating_point():
        xy = coords.detach().cpu().double().numpy()
    else:
        # Unsigned subtraction gives exact nonnegative offsets even across signed zero.
        raw = coords.detach().cpu().numpy()
        offsets = raw.astype(np.uint64) - raw.min(axis=0).astype(np.uint64)
        xy = offsets.astype(np.float64)
        if (xy >= 2.0**64).any() or not np.array_equal(xy.astype(np.uint64), offsets):
            # Two distant groups may each contain one-unit separations. No
            # single float64 origin represents them both; subtract exactly per query.
            return raw.astype(object)
    # One binary scale for both axes preserves Euclidean geometry and protects
    # the tree's squared-distance arithmetic for large or tiny coordinate units.
    exponent = int(np.frexp(np.abs(xy).max())[1])
    return np.ldexp(xy, -exponent)


def donor_geometry(coords, k):
    """Return ordered donor IDs and the relative offsets used by the current kernel."""
    xy = _metric_coordinates(coords)
    k = min(k, len(xy) - 1)
    if k < 1:
        raise ValueError("Need another spot for molecular prediction")
    if xy.dtype == object:
        neighbors = np.empty((len(xy), k), dtype=np.intp)
        offsets = np.empty((len(xy), k, 2), dtype=np.float64)
        for i, center in enumerate(xy):
            delta = xy - center
            squared = (delta**2).sum(1)
            squared[i] = np.inf
            ids = np.argsort(squared, kind="stable")[:k]
            neighbors[i] = ids
            offsets[i] = delta[ids]
        return torch.as_tensor(neighbors, device=coords.device), torch.from_numpy(offsets)
    tree = cKDTree(xy)
    radius = tree.query(xy, k=k + 1)[0][:, -1]
    # In a regular grid a unit conversion can move equidistant points a few
    # ulps apart. Include that shell before applying the spot-index tie break.
    eps = np.finfo(
        np.float32 if coords.is_floating_point() and coords.dtype != torch.float64 else np.float64
    ).eps
    # Subtracting neighboring coordinates far along a grid can lose more
    # precision than rounding their distance alone. Cap this allowance locally
    # and exclude constant axes. Exact coincident points always form their own shell.
    varying = xy.min(0) != xy.max(0)
    coord_error = (
        2 * eps * np.abs(xy * varying).max(1) if coords.is_floating_point() else np.zeros(len(xy))
    )

    def shell_end(distance, error):
        slack = np.minimum(8 * eps * distance + error, math.sqrt(eps) * distance)
        return distance + slack

    outer = shell_end(radius, coord_error)
    pools = tree.query_ball_point(xy, np.nextafter(outer, np.inf))
    result = []
    for i, pool in enumerate(pools):
        ids = np.asarray([j for j in pool if j != i], dtype=np.intp)
        delta = xy[ids] - xy[i]
        d = np.hypot(delta[:, 0], delta[:, 1])
        order = np.argsort(d, kind="stable")
        ids, d = ids[order], d[order]
        start = 0
        while start < k:
            # Anchor each shell at its shortest distance to avoid chaining close values.
            stop = np.searchsorted(d, shell_end(d[start], coord_error[i]), side="right")
            ids[start:stop].sort()
            start = stop
        result.append(ids[:k])
    neighbors = np.stack(result)
    offsets = torch.from_numpy(xy[neighbors] - xy[:, None])
    return torch.as_tensor(neighbors, device=coords.device, dtype=torch.long), offsets


def nearest_donors(coords, k):
    """Return physical neighbors ordered by distance, then by spot index within ties."""
    return donor_geometry(coords, k)[0]


class AssayKernel(nn.Module):
    """A location-conditioned mixture of unit-sphere molecular similarity kernels."""

    def __init__(self, width, hidden=32, components=3, rank=8, visible_weight=2 / 3):
        super().__init__()
        if not 0 <= visible_weight <= 1:
            raise ValueError("The visible-profile weight must lie in [0, 1]")
        self.visible_weight = visible_weight
        if width < 3:
            raise ValueError(
                "Each assay needs disjoint visible, fit and evidence coordinates (>=3)"
            )
        # Identical panels across ensemble members; only weights and perturbations vary.
        cols = torch.randperm(width, generator=torch.Generator().manual_seed(731 + width))
        hold = max(1, width // 5)
        self.register_buffer("visible", cols[2 * hold :])
        self.register_buffer("fit_cols", cols[:hold])
        self.register_buffer("evidence_cols", cols[hold : 2 * hold])
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.encode = nn.Sequential(
            nn.Linear(len(self.visible), hidden), nn.LayerNorm(hidden), nn.SiLU()
        )
        self.factors = nn.Linear(hidden, components * rank)
        self.gate = nn.Linear(hidden, components)
        self.null = nn.Linear(hidden, 1)
        self.log_temperature = nn.Parameter(torch.tensor(1.7))
        self.components, self.rank = components, rank

    def prefix(self, x):
        visible = x[:, self.visible].to(dtype=self.center.dtype)
        observed = (visible - self.center[self.visible]) / self.scale[self.visible]
        return F.normalize(observed, dim=-1), self.encode(observed)

    def embedding(self, features, dropout=0.0, seed=0):
        measured, hidden = features
        if not 0 <= dropout < 1:
            raise ValueError("View dropout must be in [0,1)")
        if dropout:
            rng = torch.Generator(device=hidden.device).manual_seed(int(seed))
            mask = torch.rand(hidden.shape, device=hidden.device, generator=rng) >= dropout
            hidden = hidden * mask / (1 - dropout)
        axes = F.normalize(self.factors(hidden).reshape(-1, self.components, self.rank), dim=-1)
        mixing = self.gate(hidden).softmax(-1).sqrt().unsqueeze(-1)
        # Concatenation gives the weighted kernel through a single inner product.
        learned = (axes * mixing).flatten(1)
        if self.visible_weight == 1:
            learned = torch.zeros_like(learned)
        else:
            learned = learned / math.sqrt(1 / (1 - self.visible_weight))
        return torch.cat([measured * math.sqrt(self.visible_weight), learned], dim=1)

    def predict_from_donors(self, x, neighbors, columns, dropout=0.0, seed=0):
        h = self.prefix(x)
        z = self.embedding(h, dropout, seed)
        logits = (z[:, None] * z[neighbors]).sum(-1) * self.log_temperature.exp()
        logits = logits - math.log(neighbors.shape[1])
        weights = torch.cat([logits, self.null(h[1])], dim=1).softmax(1)[:, :-1]
        y = (x[:, columns].to(dtype=self.center.dtype) - self.center[columns]) / self.scale[columns]
        donors = y[neighbors]
        pred = (weights[..., None] * donors).sum(1)
        return pred, y, donors, weights

    def contributions(self, x, neighbors, dropout=0.0, seed=0):
        """Directed increase in evidence-panel MSE after assigning one donor's mass to null."""
        pred, y, donors, weights = self.predict_from_donors(
            x, neighbors, self.evidence_cols, dropout, seed
        )
        removal = weights[..., None] * donors
        return (2 * (y - pred)[:, None] * removal + removal.square()).mean(-1)


class MolecularTeacher(nn.Module):
    def __init__(self, dims, hidden=32, components=3, rank=8, donors=12, visible_weight=2 / 3):
        super().__init__()
        if len(dims) not in SUPPORTED_ASSAY_COUNTS or min(hidden, components, rank, donors) < 1:
            raise ValueError("Expected 2 to 5 assays and positive teacher dimensions")
        self.modality_names = tuple(dims)
        self.modality_dims = dict(dims)
        self.options = dict(
            hidden=hidden,
            components=components,
            rank=rank,
            donors=donors,
            visible_weight=visible_weight,
        )
        self.fit_schedule = None
        self.assays = nn.ModuleDict(
            {m: AssayKernel(p, hidden, components, rank, visible_weight) for m, p in dims.items()}
        )

    def relation_view(self, inputs, modality, dropout=0.0, seed=0):
        assay = self.assays[modality]
        return assay.embedding(assay.prefix(inputs.x[modality]), dropout, seed)

    def constant_visible_assays(self, inputs):
        """Panels whose visible values cannot distinguish any two spots in this section."""
        constant = []
        for name, assay in self.assays.items():
            x = inputs.x[name]
            panel = x.index_select(1, assay.visible.to(x.device)).to(dtype=assay.center.dtype)
            if torch.equal(panel, panel[:1].expand_as(panel)):
                constant.append(name)
        return constant

    def fit(self, inputs, epochs=200, learning_rate=0.003, weight_decay=0.01, gradient_clip=5.0):
        if epochs < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Independent teachers require positive epochs and learning rate")
        if not 0 < gradient_clip < math.inf or not 0 <= weight_decay < math.inf:
            raise ValueError("Invalid teacher gradient limit or weight decay")
        neighbors = nearest_donors(inputs.coords, self.options["donors"])
        opt = torch.optim.AdamW(self.parameters(), lr=learning_rate, weight_decay=weight_decay)
        features = {m: inputs.x[m].to(dtype=assay.center.dtype) for m, assay in self.assays.items()}
        for m, assay in self.assays.items():
            x = features[m]
            assay.center.copy_(x.mean(0))
            assay.scale.copy_(x.std(0, unbiased=False).clamp_min(1e-5))
        for _ in range(epochs):
            loss = torch.zeros((), device=inputs.coords.device)
            for m, assay in self.assays.items():
                pred, y, _, _ = assay.predict_from_donors(features[m], neighbors, assay.fit_cols)
                loss = loss + F.mse_loss(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.parameters(), gradient_clip, error_if_nonfinite=True
            )
            opt.step()
        self.fit_schedule = dict(
            epochs=epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            gradient_clip=gradient_clip,
        )
        return self.eval().requires_grad_(False)

    def save(self, path, inputs, seed):
        state = {k: v.cpu() for k, v in self.state_dict().items()}
        payload = dict(
            kind=TEACHER_KIND,
            dims=self.modality_dims,
            options=self.options,
            training_input=inputs.fingerprint(),
            seed=seed,
            state=state,
            fit_schedule=self.fit_schedule,
        )
        atomic_save(dict(payload=payload, sha256=content_hash(payload)), path)

    @classmethod
    def load(cls, path, inputs=None, device="cpu", *, expected_seed=None):
        saved = load_tensors(Path(path))
        p = saved["payload"]
        if saved["sha256"] != content_hash(p) or p["kind"] != TEACHER_KIND:
            raise ValueError("Invalid independent teacher checkpoint")
        if inputs is not None and (
            inputs.fingerprint() != p["training_input"] or inputs.dims != p["dims"]
        ):
            raise ValueError("Teacher training inputs mismatch")
        if expected_seed is not None and p["seed"] != expected_seed:
            raise ValueError("Teacher seed mismatch")
        model = cls(p["dims"], **p["options"])
        model.load_state_dict(p["state"])
        if not isinstance(p.get("fit_schedule"), dict):
            raise ValueError("Missing teacher training schedule")
        model.fit_schedule = p["fit_schedule"]
        return model.to(device).eval().requires_grad_(False)
