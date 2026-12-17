"""Public GatorTrust training and inference API.

The independent student and teacher classes live in gatortrust/model. Fit the
domain readout after training so annotations cannot reach the model.
"""

import json
import os
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from gatortrust import FieldInputs, GatorTrust
from gatortrust.core.io import content_hash, load_tensors, write_json
from gatortrust.model import load_run, predict_run, run_pipeline
from gatortrust.model.field_pipeline import (
    DEFAULT,
    merge,
    reserve_output,
    resolve_device,
)
from gatortrust.model.molecular_teacher import MolecularTeacher
from utils import evaluate, read_reference, sha256, write_spots

__all__ = ["GatorTrust", "MolecularTeacher", "FieldInputs", "fit", "replay", "load_run"]


def _runtime():
    base = Path(__file__).resolve().parent
    code = [base / n for n in ("main.py", "utils.py", "GatorTrust.py")] + sorted(
        (base / "gatortrust").rglob("*.py")
    )
    sources = {file.relative_to(base).as_posix(): sha256(file) for file in code}
    return dict(
        python=platform.python_version(),
        source_sha256=sources,
        packages={
            name: version(name)
            for name in (
                "torch",
                "numpy",
                "scipy",
                "scikit-learn",
                "PyYAML",
                "anndata",
                "scanpy",
                "scikit-misc",
            )
        },
        cuda=torch.version.cuda,
        cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )


def _prepare_reference(reference, spot_ids, k):
    """Derive only K from annotations. Keep spot labels outside the training pipeline."""
    if reference is None:
        return k, None
    truth, valid = read_reference(reference, spot_ids)
    if not valid.any():
        return k, None
    count = len(np.unique(truth[valid]))
    if k is not None and count != k:
        raise ValueError("Number of valid reference classes differs from K")
    checksum = content_hash(truth.tolist()) if isinstance(reference, dict) else sha256(reference)
    return count, (truth, valid, checksum)


def _export(dest, data_dir, inp, device, k, scoring):
    z, weights, risk = [
        np.load(data_dir / f"{key}.npy", allow_pickle=False)
        for key in ("embeddings", "fusion_weights", "risk_cvar")
    ]
    if not all(np.isfinite(arr).all() for arr in (z, weights, risk)):
        raise ValueError("Nonfinite model output")
    if not np.allclose(weights.sum(1), 1.0, atol=1e-5):
        raise ValueError("Modality weights must sum to one")
    result = dict(
        model_name=GatorTrust.model_name,
        dataset=inp.dataset_id,
        modalities=list(inp.modalities),
        spots=inp.n,
        input_hash=inp.fingerprint(),
        K=k,
        device=device,
        runtime=_runtime(),
    )
    labels = None
    if k is not None:
        state = load_tensors(data_dir / "clustering_state.pt")["payload"]
        labels = state["labels"].numpy()
        if state["method"] != "mclust" or state["n_domains"] != k or len(np.unique(labels)) != k:
            raise ValueError("Unexpected mclust domain count or method")
        result["readout"] = {
            key: state[key] for key in ("method", "seed", "mclust_version", "covariance_model")
        }
    write_spots(dest / "spots.tsv", inp, labels, weights, risk)
    if scoring is not None:
        truth, valid, result["reference_sha256"] = scoring
        result["evaluated_spots"] = int(valid.sum())
        result["metrics"] = evaluate(truth[valid], labels[valid])
        write_json(result["metrics"], dest / "metrics.json")
    return result


def _complete(dest, record):
    record["status"] = "COMPLETE"
    write_json(record, dest / "run.json")
    return record


def fit(inputs, output, training=None, *, k=None, clustering=None, reference=None, origin=None):
    """Fit one section. Supply processed FieldInputs or a saved bundle path."""
    cfg = merge(DEFAULT, training or {})
    cfg["device"] = resolve_device(cfg["device"])
    cfg["clustering"] = merge(cfg["clustering"], clustering or {})
    supplied = cfg["clustering"]["n_domains"]
    if supplied is not None and k is not None and k != supplied:
        raise ValueError("Inconsistent domain counts")
    inp = inputs.validate() if isinstance(inputs, FieldInputs) else FieldInputs.load(inputs)
    k, scoring = _prepare_reference(reference, inp.spot_ids, supplied if k is None else k)
    cfg["clustering"]["n_domains"] = k
    if k is not None and not 2 <= k < inp.n:
        raise ValueError("K must be at least two and smaller than the spot count")
    if cfg["threads"] < 1 or not 0 <= cfg["seed"] < 2**32 - 10000:
        raise ValueError("Invalid thread count or seed")
    with reserve_output(output) as dest, tempfile.TemporaryDirectory(dir=dest) as tmp:
        bundle = Path(tmp) / "inputs.pt"
        inp.save(bundle)
        manifest = run_pipeline(bundle, dest / "model", cfg, compact=True)
        record = _export(dest, dest / "model", inp, cfg["device"], k, scoring)
        record.update(
            origin=origin or {},
            model_manifest_hash=content_hash(manifest),
            training_seed=cfg["seed"],
        )
        return _complete(dest, record)


def replay(run, output, *, device="cpu", reference=None):
    """Recompute same-section outputs with the saved student and fitted readout."""
    run = Path(run)
    rec = json.loads((run / "run.json").read_text())
    manifest = json.loads((run / "model/manifest.json").read_text())
    if rec["status"] != "COMPLETE" or content_hash(manifest) != rec["model_manifest_hash"]:
        raise ValueError("Run incomplete or model manifest mismatch")
    inp = FieldInputs.load(run / "model/inputs.pt")
    if inp.fingerprint() != rec["input_hash"]:
        raise ValueError("Input hash mismatch")
    cfg = json.loads((run / "model/config.json").read_text())
    if rec.get("model_name") != GatorTrust.model_name or rec["K"] != cfg["clustering"]["n_domains"]:
        raise ValueError("Stored model name or domain count mismatch")
    if rec["K"] is None and reference is not None:
        raise ValueError("An embedding-only run has no fitted domains to score")
    _, scoring = _prepare_reference(reference, inp.spot_ids, rec["K"])
    with reserve_output(output) as dest:
        predict_run(run / "model", dest / "prediction", device)
        result = _export(dest, dest / "prediction", inp, device, rec["K"], scoring)
        result.update(replayed_from=sha256(run / "run.json"))
        return _complete(dest, result)
