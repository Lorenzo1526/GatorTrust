"""Read processed AnnData matrices, align spots and score domain assignments."""

import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    completeness_score,
    fowlkes_mallows_score,
    normalized_mutual_info_score,
)
from sklearn.metrics.cluster import contingency_matrix
from sklearn.neighbors import NearestNeighbors

from gatortrust import FieldInputs
from gatortrust.core.graphs import canonical, directed


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def knn_graph(values, neighbors):
    """Symmetrize Euclidean kNN, ordering retrieved ties by spot index."""
    n = len(values)
    if not 0 < neighbors < n:
        raise ValueError("Neighbor count must be between 1 and number of spots minus one")
    model = NearestNeighbors(
        n_neighbors=min(n - 1, neighbors + 1), metric="euclidean", algorithm="brute", n_jobs=1
    ).fit(np.asarray(values, dtype=np.float64))
    dist, idx = model.kneighbors()
    order = np.lexsort((idx, dist), axis=1)[:, :neighbors]
    pairs = np.stack(
        (np.repeat(np.arange(n), neighbors), np.take_along_axis(idx, order, axis=1).ravel())
    )
    return directed(canonical(torch.from_numpy(pairs).long(), n))


def _dense(array, name):
    if array is None or len(array.shape) != 2 or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real matrix")
    if np.prod(array.shape) > 100_000_000:
        raise ValueError(f"{name} is too large. Supply reduced features, such as PCA or LSI.")
    x = array.toarray() if sparse.issparse(array) else np.asarray(array)
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite values in {name}")
    return np.ascontiguousarray(x)


def load_modalities(specs, dataset="section", spatial_k=6, molecular_k=10):
    """Align by barcode before comparing coordinates. Ignore all annotation columns."""
    import anndata as ad

    if not 2 <= len(specs) <= 5:
        raise ValueError("Supply 2 to 5 modalities")
    ids, xy, features, columns = None, None, {}, {}
    used = set()
    for spec in specs:
        name, sep, filename = spec.partition("=")
        if not sep or not filename or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name):
            raise ValueError("Expected NAME=path.h5ad, e.g. RNA=Data/RNA.h5ad")
        path = Path(filename).resolve()
        if name in features or path in used or hasattr(torch.nn.ModuleDict(), name):
            raise ValueError(f"Duplicate file or invalid/duplicate modality name: {name}")
        used.add(path)
        a = ad.read_h5ad(path)
        if not a.obs_names.is_unique or not a.var_names.is_unique:
            raise ValueError(f"{name} requires unique spot and feature IDs")
        if ids is None:
            ids = a.obs_names.copy()
            if len(ids) < 3 or not all(str(v).strip() for v in ids):
                raise ValueError("Need at least three nonempty spot IDs")
        loc = a.obs_names.get_indexer(ids)
        if len(a) != len(ids) or (loc < 0).any():
            raise ValueError(f"Spot ID set differs for {name}")
        x = _dense(a.X, name)[loc].astype(np.float32, copy=False)
        features[name] = torch.from_numpy(x)
        columns[name] = tuple(map(str, a.var_names))
        if "spatial" in a.obsm:
            coords = _dense(a.obsm["spatial"], "spatial")[loc]
            if coords.shape != (len(ids), 2):
                raise ValueError("Expected two spatial coordinates per spot")
            if xy is not None and not np.allclose(coords, xy, rtol=0, atol=1e-6):
                raise ValueError(f"Spatial coordinates disagree after alignment for {name}")
            if xy is None:
                xy = coords
    if xy is None:
        raise ValueError('At least one modality must provide obsm["spatial"]')
    n = len(ids)
    graphs = {m: knn_graph(x, min(molecular_k, n - 1)) for m, x in features.items()}
    return FieldInputs(
        features,
        torch.from_numpy(xy),
        knn_graph(xy, min(spatial_k, n - 1)),
        graphs,
        tuple(map(str, ids)),
        dataset,
        columns,
    ).validate()


def read_reference(path, spots):
    """The complete ID set is mandatory. A blank label excludes a spot from scoring."""
    if Path(path).suffix == ".npz":
        with np.load(path, allow_pickle=False) as arr:
            ids = list(map(str, arr["spot_ids"]))
            valid, truth = arr["valid"], arr["truth"]
            if valid.dtype.kind != "b" or valid.shape != (len(ids),) or truth.shape != valid.shape:
                raise ValueError("Malformed reference arrays")
            rows = [(s, str(t) if v else "") for s, t, v in zip(ids, truth, valid)]
    else:
        with Path(path).open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            if reader.fieldnames != ["spot_id", "label"]:
                raise ValueError("Use a TSV header of spot_id and label")
            rows = []
            for row in reader:
                if None in row or row["label"] is None:
                    raise ValueError("Malformed reference row")
                rows.append((row["spot_id"], row["label"].strip()))
    labels = dict(rows)
    ids = list(map(str, spots))
    if len(labels) != len(rows) or len(ids) != len(labels) or set(ids) != set(labels):
        raise ValueError("Reference requires each spot ID exactly once")
    truth = np.asarray([labels[x] for x in ids])
    return truth, truth != ""


def evaluate(truth, pred):
    table = contingency_matrix(truth, pred)

    def pairs(x):
        return int((x * (x - 1) // 2).sum())

    tp = pairs(table)
    union = pairs(table.sum(0)) + pairs(table.sum(1)) - tp
    scores = {
        "ARI": adjusted_rand_score(truth, pred),
        "NMI": normalized_mutual_info_score(truth, pred),
        "AMI": adjusted_mutual_info_score(truth, pred),
        "FMI": fowlkes_mallows_score(truth, pred),
        "Purity": table.max(0).sum() / len(pred),
        "Completeness": completeness_score(truth, pred),
        "Jaccard Index": tp / union if union else 1.0,
    }
    return {k: float(v) for k, v in scores.items()}


def write_spots(path, inputs, labels, weights, risk):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(["spot_id", "domain", "risk", *(f"weight_{m}" for m in inputs.modalities)])
        for i, key in enumerate(inputs.spot_ids):
            writer.writerow(
                [
                    key,
                    "" if labels is None else int(labels[i]),
                    float(risk[i]),
                    *weights[i].tolist(),
                ]
            )
