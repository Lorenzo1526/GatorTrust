"""Public GatorTrust training and inference API.

The independent student and teacher classes live in gatortrust/v2. Fit the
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

from gatortrust import FieldInputs, GatorTrust, readout
from gatortrust.core.io import atomic_save, content_hash, load_tensors, write_json
from gatortrust.v2 import load_run, predict_run, run_pipeline
from gatortrust.v2.field_pipeline import DEFAULT, merge, reserve_output
from gatortrust.v2.molecular_teacher import MolecularTeacher
from utils import evaluate, read_reference, sha256, write_spots

__all__ = ["GatorTrust", "MolecularTeacher", "FieldInputs", "fit", "replay", "load_run"]

READOUT = dict(
    method="kmeans",
    pca=0,
    standardize=True,
    smoothing=0.0,
    smoothing_steps=1,
    coordinate_weight=0.0,
    seed=1,
    n_init=5,
    max_iter=100,
    regularization=1e-4,
)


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
            for name in ("torch", "numpy", "scipy", "scikit-learn", "PyYAML", "anndata")
        },
        cuda=torch.version.cuda,
        cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )


def _prepare_reference(reference, spot_ids, k):
    """Validate optional labels before fitting. Only the scorer uses the labels."""
    if reference is None:
        return None
    if k is None:
        raise ValueError("Specify K before using a reference")
    truth, valid = read_reference(reference, spot_ids)
    if len(np.unique(truth[valid])) != k:
        raise ValueError("Number of valid reference classes differs from K")
    return truth, valid, sha256(reference)


def _export(dest, data_dir, inp, device, k, scoring, config=None, state=None):
    z, weights, risk = [
        np.load(data_dir / f"{key}.npy", allow_pickle=False)
        for key in ("embeddings", "fusion_weights", "risk_cvar")
    ]
    if not all(np.isfinite(arr).all() for arr in (z, weights, risk)):
        raise ValueError("Nonfinite model output")
    if not np.allclose(weights.sum(1), 1.0, atol=1e-5):
        raise ValueError("Modality weights must sum to one")
    result = dict(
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
        args = (
            torch.from_numpy(z).to(device),
            inp.coords.to(device, dtype=torch.float32),
            inp.graph_sp.to(device),
        )
        if state is None:
            labels, state = readout.fit(*args, k, config)
            if not torch.equal(labels, readout.predict(*args, state)):
                raise RuntimeError("Inconsistent fitted readout")
            atomic_save(readout.tensors_to(state, "cpu"), dest / "readout.pt")
            result["readout_sha256"] = sha256(dest / "readout.pt")
        else:
            labels = readout.predict(*args, readout.tensors_to(state, device))
        if torch.unique(labels).numel() != k:
            raise ValueError("Readout did not produce K nonempty clusters")
        labels = labels.cpu().numpy()
        result["readout"] = state["config"]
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


def fit(inputs, output, training, *, k=None, clustering=None, reference=None, origin=None):
    """Fit one section. Supply processed FieldInputs or a saved bundle path."""
    cfg = merge(DEFAULT, training)
    if cfg["clustering"]["method"] != "none":
        raise ValueError("Pass readout settings separately from training")
    inp = inputs.validate() if isinstance(inputs, FieldInputs) else FieldInputs.load(inputs)
    if k is not None and not 2 <= k < inp.n:
        raise ValueError("K must be at least two and smaller than the spot count")
    scoring = _prepare_reference(reference, inp.spot_ids, k)
    if min(inp.dims.values()) < 3 or cfg["evidence"]["k_select"] >= inp.n - 1:
        raise ValueError("Use three or more features per assay and k_select < n_spots - 1")
    if cfg["threads"] < 1 or not 0 <= cfg["seed"] < 2**32 - 10000:
        raise ValueError("Invalid thread count or seed")
    ro = merge({**READOUT, "seed": cfg["seed"]}, clustering or {})
    with reserve_output(output) as dest, tempfile.TemporaryDirectory(dir=dest) as tmp:
        bundle = Path(tmp) / "inputs.pt"
        inp.save(bundle)
        manifest = run_pipeline(bundle, dest / "model", cfg, compact=True)
        record = _export(dest, dest / "model", inp, cfg["device"], k, scoring, ro)
        record.update(
            origin=origin or {},
            model_manifest_hash=content_hash(manifest),
            training_seed=cfg["seed"],
            variant="full",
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
    state = None
    if rec["K"] is not None:
        if sha256(run / "readout.pt") != rec["readout_sha256"]:
            raise ValueError("Fitted readout checksum mismatch")
        state = load_tensors(run / "readout.pt")
        if state["K"] != rec["K"] or state["config"] != rec["readout"]:
            raise ValueError("Fitted readout mismatch")
    scoring = _prepare_reference(reference, inp.spot_ids, rec["K"])
    with reserve_output(output) as dest:
        predict_run(run / "model", dest / "prediction", device)
        result = _export(dest, dest / "prediction", inp, device, rec["K"], scoring, state=state)
        result.update(replayed_from=sha256(run / "run.json"), variant=rec["variant"])
        return _complete(dest, result)
