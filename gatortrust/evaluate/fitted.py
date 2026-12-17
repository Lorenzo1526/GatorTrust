"""Fixed-K spatial domains from the R package mclust."""

import csv
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from ..core.io import atomic_save, content_hash, load_tensors


def _rscript(executable, code, *arguments):
    binary = shutil.which(str(executable or "Rscript"))
    if not binary:
        raise RuntimeError("Install R and mclust or specify --rscript /path/to/Rscript")
    proc = subprocess.run(
        [binary, "--vanilla", "-e", code, *map(str, arguments)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode:
        message = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"R mclust failed. {message}")
    return proc.stdout.strip()


def check_clustering(settings, n_spots, seed):
    if settings["method"] != "mclust":
        raise ValueError("GatorTrust uses mclust for domain identification")
    k = settings["n_domains"]
    if k is None:
        return
    if type(k) is not int or not 2 <= k < n_spots:
        raise ValueError("K must be at least two and smaller than the spot count")
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("The mclust seed must be an integer in [0, 2147483647]")
    _rscript(
        settings.get("rscript"),
        'if (!requireNamespace("mclust", quietly=TRUE)) '
        'stop("Install the R package mclust before clustering")',
    )


_FIT = """
args <- commandArgs(trailingOnly=TRUE)
suppressPackageStartupMessages(library(mclust))
x <- as.matrix(read.csv(args[1], header=FALSE, check.names=FALSE))
k <- as.integer(args[3])
set.seed(as.integer(args[4]))
fit <- Mclust(x, G=k, verbose=FALSE)
if (is.null(fit$classification) || length(unique(fit$classification)) != k)
    stop("mclust did not return K nonempty domains")
write.table(fit$classification, args[2], row.names=FALSE, col.names=FALSE, quote=FALSE)
saveRDS(fit, args[5])
cat(as.character(packageVersion("mclust")), fit$modelName, sep="\t")
"""


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cluster_and_save(
    z,
    gates,
    inputs,
    output,
    clustering,
    seed,
    replay=None,
    *,
    path_names=None,
    expected_state_hash=None,
):
    """Fit on the joint embedding once. Replay verifies the original fitted state."""
    if clustering["method"] != "mclust":
        raise ValueError("Expected mclust")
    k = clustering["n_domains"]
    if k is None or not 2 <= k < len(z) or not np.isfinite(z).all():
        raise ValueError("Expected finite embeddings and a valid fixed domain count")
    state = dict(
        schema="GatorTrust-clustering",
        method="mclust",
        seed=seed,
        n_domains=k,
        embedding_hash=content_hash(torch.from_numpy(z)),
    )
    rds = output / "clusterer.rds"
    if replay is None:
        with tempfile.TemporaryDirectory(prefix="gatortrust-") as tmp:
            source, target = Path(tmp) / "z.csv", Path(tmp) / "labels.txt"
            np.savetxt(source, z, delimiter=",")
            info = _rscript(clustering.get("rscript"), _FIT, source, target, k, seed, rds.resolve())
            state["mclust_version"], state["covariance_model"] = info.split()
            labels = np.loadtxt(target, dtype=np.int64, ndmin=1)
        state["rds_sha256"] = _digest(rds)
        state["labels"] = torch.from_numpy(labels)
    else:
        stored = load_tensors(Path(replay) / "clustering_state.pt")
        payload = stored["payload"]
        if content_hash(payload) != stored["sha256"]:
            raise ValueError("Clustering state checksum mismatch")
        if stored["sha256"] != expected_state_hash:
            raise ValueError("Clustering state does not belong to this training run")
        if any(payload.get(key) != value for key, value in state.items()):
            raise ValueError("mclust replay requires identical embeddings, seed and K")
        saved_rds = Path(replay) / "clusterer.rds"
        if _digest(saved_rds) != payload["rds_sha256"]:
            raise ValueError("mclust RDS checksum mismatch")
        shutil.copy2(saved_rds, rds)
        state = payload
        labels = state["labels"].numpy()
    if labels.shape != (len(z),) or not np.array_equal(np.unique(labels), np.arange(1, k + 1)):
        raise ValueError("mclust did not return exactly K nonempty domains")
    np.savetxt(output / "predicted_labels.txt", labels, fmt="%d")
    with (output / "clustering_labels.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["spot_id", "domain"])
        writer.writerows(zip(inputs.spot_ids, labels.tolist()))
    with (output / "domain_coalition_profiles.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["domain", *(path_names or inputs.modalities)])
        for label in np.unique(labels):
            writer.writerow([int(label), *gates[labels == label].mean(0).tolist()])
    digest = content_hash(state)
    atomic_save({"payload": state, "sha256": digest}, output / "clustering_state.pt")
    return digest
