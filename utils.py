"""Read raw or processed AnnData matrices, align spots and score domain assignments."""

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
from gatortrust.preprocessing import preprocess_counts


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


def load_modalities(specs, dataset="section", spatial_k=8, molecular_k=10, **kwargs):
    """Return the processed field only, without reference labels."""
    return load_section(specs, dataset, spatial_k, molecular_k, annotation_key=None, **kwargs)[0]


def load_section(
    specs,
    dataset="section",
    spatial_k=8,
    molecular_k=10,
    *,
    processed=False,
    counts_layer=None,
    annotation_key="annotation",
    seed=1,
):
    """Align by ID. Keep optional reference labels outside the training inputs."""
    import anndata as ad

    if not 2 <= len(specs) <= 5:
        raise ValueError("Supply 2 to 5 modalities")
    if processed and counts_layer is not None:
        raise ValueError("A counts layer cannot be combined with --processed")
    names = [spec.partition("=")[0].upper() for spec in specs]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate modality name")
    if not processed and not set(names) <= {"RNA", "ADT", "ATAC"}:
        raise ValueError("Use --processed for assays other than RNA, ADT and ATAC")
    annotation = None
    details = {}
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
        if annotation_key is not None and annotation_key in a.obs:
            labels = a.obs[annotation_key].astype("string").fillna("").str.strip().iloc[loc]
            candidate = dict(zip(map(str, ids), labels.tolist()))
            if (
                annotation is not None
                and any(candidate.values())
                and any(annotation.values())
                and candidate != annotation
            ):
                raise ValueError(
                    "Annotations disagree after alignment. Supply --reference explicitly."
                )
            if annotation is None or any(candidate.values()):
                annotation = candidate
        if processed:
            x = _dense(a.X, name)[loc].astype(np.float32, copy=False)
            columns[name] = tuple(map(str, a.var_names))
            details[name] = dict(processed=True, components=x.shape[1])
        else:
            if counts_layer is not None and counts_layer not in a.layers:
                raise ValueError(f"Missing counts layer {counts_layer!r} for {name}")
            matrix = a.X if counts_layer is None else a.layers[counts_layer]
            if matrix is None:
                raise ValueError(f"Missing count matrix for {name}")
            x, columns[name], details[name] = preprocess_counts(matrix[loc], name, names, seed)
            details[name]["source"] = "X" if counts_layer is None else f"layers/{counts_layer}"
        features[name] = torch.from_numpy(x)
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
    inputs = FieldInputs(
        features,
        torch.from_numpy(xy),
        knn_graph(xy, min(spatial_k, n - 1)),
        graphs,
        tuple(map(str, ids)),
        dataset,
        columns,
    ).validate()
    return inputs, annotation, details


def read_reference(path, spots):
    """The complete ID set is mandatory. A blank label excludes a spot from scoring."""
    import pandas as pd

    def clean(value):
        return "" if pd.isna(value) else str(value).strip()

    if isinstance(path, dict):
        rows = [(str(key), clean(value)) for key, value in path.items()]
    elif Path(path).suffix == ".npz":
        with np.load(path, allow_pickle=False) as arr:
            ids = list(map(str, arr["spot_ids"]))
            valid, truth = arr["valid"], arr["truth"]
            if valid.dtype.kind != "b" or valid.shape != (len(ids),) or truth.shape != valid.shape:
                raise ValueError("Malformed reference arrays")
            rows = [(s, clean(t) if v else "") for s, t, v in zip(ids, truth, valid)]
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
