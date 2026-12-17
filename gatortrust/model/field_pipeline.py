"""Independent training, serialisation, prediction and frozen section transfer."""

import json
import os
import random
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ..core.io import atomic_save, content_hash, load_tensors, write_json
from ..evaluate.fitted import check_clustering, cluster_and_save
from .assays import FIELD_KINDS, resolve_field_kind
from .evidence import (
    PairedEvidenceCache,
    PairedEvidenceConfig,
    estimate_paired_evidence,
)
from .field import FieldInputs, GatorTrust
from .molecular_teacher import TEACHER_KIND, MolecularTeacher, nearest_donors

DEFAULT = {
    "model_name": "GatorTrust",
    "student_kind": "auto",
    "seed": 1,
    "device": "auto",
    "threads": 2,
    "student": {
        "hidden_dim": 64,
        "neighbors": 8,
        "support_offset": 0.1,
        "risk_scenarios": 12,
        "risk_alpha": 0.75,
        "risk_strength": 0.25,
    },
    "molecular_teacher": {
        "hidden": 32,
        "components": 3,
        "rank": 8,
        "donors": 12,
        "visible_weight": 2 / 3,
        "learning_rate": 0.003,
        "weight_decay": 0.01,
    },
    "evidence": {k: v for k, v in asdict(PairedEvidenceConfig()).items() if k != "seed"},
    "train": {
        "teacher_epochs": 200,
        "student_epochs": 200,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "mask_rate": 0.25,
        "gradient_clip": 5.0,
        "smooth_l1_beta": 1.0,
    },
    "clustering": {"method": "mclust", "n_domains": None, "rscript": None, "seed": None},
}


def merge(base, extra):
    out = deepcopy(base)
    for k, v in extra.items():
        if k not in base:
            raise ValueError(f"Unknown field-model setting {k}")
        out[k] = merge(base[k], v) if isinstance(base[k], dict) else v
    return out


def configuration(path=None, *, expected_hash=None):
    if not path:
        return deepcopy(DEFAULT)
    path = Path(path)
    raw = (
        json.loads(path.read_text()) if path.suffix == ".json" else yaml.safe_load(path.read_text())
    )
    cfg = merge(DEFAULT, raw or {})
    if expected_hash is not None and content_hash(cfg) != expected_hash:
        raise ValueError("Saved field configuration checksum mismatch")
    return cfg


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(device):
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        device = "cuda:0"
    parsed = torch.device(device)
    if parsed.type not in ("cpu", "cuda") or (
        parsed.type == "cuda" and parsed.index >= torch.cuda.device_count()
    ):
        raise ValueError("Choose an available CPU or CUDA device")
    return device


def runtime(cfg):
    if (
        cfg["student_kind"] not in ("auto", *FIELD_KINDS.values())
        or cfg["model_name"] != "GatorTrust"
    ):
        raise ValueError("Incompatible architecture configuration")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def fresh(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(path)
    return path


@contextmanager
def reserve_output(path):
    """Admit one writer, including when callers supply an existing empty directory."""
    path = fresh(path)
    marker = path / ".gatortrust-writer"
    marker.touch(exist_ok=False)
    try:
        # A competing run may have finished between fresh() and the exclusive create.
        if any(entry != marker for entry in path.iterdir()):
            raise FileExistsError(path)
        yield path
    finally:
        marker.unlink()


def _write_status(dest, status, **details):
    pending = dest / ".status.pending"
    write_json({"status": status, **details}, pending)
    pending.replace(dest / "status.json")


def fallback_demo(n, seed, assays=2):
    from ..core.graphs import canonical, directed

    rng = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=rng)

    def knn(x):
        neighbors = min(n - 1, 5)
        ids = torch.cdist(x, x).fill_diagonal_(float("inf")).argsort(dim=1)[:, :neighbors]
        return directed(
            canonical(torch.stack((torch.arange(n).repeat_interleave(neighbors), ids.flatten())), n)
        )

    if assays not in FIELD_KINDS:
        raise ValueError("Expected 2 to 5 assays")
    panels = [("RNA", 10), ("ADT", 6), ("ATAC", 9), ("H3K27ac", 8), ("H3K27me3", 7)]
    x = {
        m: xy @ torch.randn(2, d, generator=rng) + 0.1 * torch.randn(n, d, generator=rng)
        for m, d in panels[:assays]
    }
    return FieldInputs(
        x,
        xy,
        knn(xy),
        {m: knn(v) for m, v in x.items()},
        tuple(map(str, range(n))),
        "synthetic",
    )


def train_student(model, inp, cfg):
    tr = cfg["train"]
    seed_all(cfg["seed"] + 10000)
    if (
        not 0 < tr["mask_rate"] < 1
        or tr["student_epochs"] < 1
        or not 0 < tr["smooth_l1_beta"] < float("inf")
        or not 0 < tr["gradient_clip"] < float("inf")
    ):
        raise ValueError("Invalid denoising schedule")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tr["learning_rate"], weight_decay=tr["weight_decay"]
    )
    x = {m: t.to(dtype=model.encoders[m][0].weight.dtype) for m, t in inp.x.items()}
    mu = {m: t.mean(0) for m, t in x.items()}
    sd = {m: t.std(0, unbiased=False).clamp_min(0.1) for m, t in x.items()}
    model.train()
    model.initialize_reference()
    losses = []
    for step in range(tr["student_epochs"]):
        corrupted = {}
        masks = {}
        for m, t in x.items():
            masks[m] = torch.rand_like(t) < tr["mask_rate"]
            corrupted[m] = torch.where(masks[m], mu[m], t)
        q = model(corrupted)
        loss = 0.0
        for m, t in x.items():
            error = F.smooth_l1_loss(
                q["reconstructions"][m] / sd[m],
                t / sd[m],
                reduction="none",
                beta=tr["smooth_l1_beta"],
            )
            loss = loss + (error * masks[m]).sum() / masks[m].sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), tr["gradient_clip"], error_if_nonfinite=True
        )
        optimizer.step()
        if step % 25 == 0 or step + 1 == tr["student_epochs"]:
            losses.append([step + 1, float(loss.detach())])
    model.eval()
    return losses


def save_student(model, path):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    metadata = dict(
        schema=model.student_kind,
        state_hash=content_hash(state),
        input_hash=model.input_hash,
        evidence_hash=model.evidence_hash,
        student_options=model.forward_options,
    )
    binding = content_hash(metadata)
    atomic_save({**metadata, "binding_hash": binding, "state_dict": state}, path)
    return binding


def export(model, inp, path, cfg, compact=False, replay=None, expected_state_hash=None):
    with torch.no_grad():
        q = model.eval()(inp.x, refresh_risk=True)
    z = q["z"].cpu().numpy()
    g = q["gates"].cpu().numpy()
    np.save(path / "embeddings.npy", z)
    np.save(path / "fusion_weights.npy", g)
    np.save(path / "risk_cvar.npy", q["risk"]["cvar"].cpu().numpy())
    if not compact:
        np.savetxt(path / "embedding.txt", z, fmt="%.9g", delimiter="\t")
    if cfg["clustering"]["n_domains"] is not None:
        return cluster_and_save(
            z,
            g,
            inp,
            path,
            cfg["clustering"],
            cfg["clustering"]["seed"],
            replay,
            path_names=inp.modalities,
            expected_state_hash=expected_state_hash,
        )


def run_pipeline(
    inputs_path, output, config, teacher_paths=None, cache_path=None, *, compact=False
):
    cfg = merge(DEFAULT, config)
    cpu = FieldInputs.load(inputs_path)
    cfg["student_kind"] = resolve_field_kind(len(cpu.modalities), cfg["student_kind"])
    runtime(cfg)
    if cfg["clustering"]["seed"] is None:
        cfg["clustering"]["seed"] = cfg["seed"]
    with reserve_output(output) as dest:
        _write_status(dest, "RUNNING")
        return _fit_field(cpu, cfg, dest, teacher_paths, cache_path, compact)


def _fit_field(cpu, cfg, dest, teacher_paths, cache_path, compact):
    try:
        cfg["device"] = device = resolve_device(cfg["device"])
        check_clustering(cfg["clustering"], cpu.n, cfg["clustering"]["seed"])
        inp = cpu.to(device)
        cpu.save(dest / "inputs.pt")
        write_json(cfg, dest / "config.json")
        ec = PairedEvidenceConfig(seed=cfg["seed"], **cfg["evidence"])
        if teacher_paths is not None and len(teacher_paths) != ec.teacher_count:
            raise ValueError("Incomplete teacher ensemble")
        opts = cfg["molecular_teacher"].copy()
        donors = nearest_donors(inp.coords, opts["donors"])
        expected_fit = dict(
            epochs=cfg["train"]["teacher_epochs"],
            learning_rate=opts.pop("learning_rate"),
            weight_decay=opts.pop("weight_decay"),
            gradient_clip=cfg["train"]["gradient_clip"],
        )
        teachers = []
        for i in range(ec.teacher_count):
            s = cfg["seed"] + 1009 * i
            seed_all(s)
            if teacher_paths is None:
                t = MolecularTeacher(cpu.dims, **opts)
                t = t.to(device).fit(inp, **expected_fit)
            else:
                path = teacher_paths[i]
                t = MolecularTeacher.load(path, cpu, device, expected_seed=s)
                if t.options != opts:
                    raise ValueError("Teacher configuration mismatch")
                if t.fit_schedule != expected_fit:
                    raise ValueError(
                        "Teacher training schedule mismatch; retrain or use the original settings"
                    )
            t.save(dest / f"teacher_{i}.ckpt", cpu, s)
            teachers.append(t)
        hashes = [content_hash(t.state_dict()) for t in teachers]
        cache = (
            estimate_paired_evidence(teachers, cpu, ec, device)
            if cache_path is None
            else PairedEvidenceCache.load(cache_path, cpu, hashes)
        )
        if (
            cache.provenance["config"] != asdict(ec)
            or cache.provenance.get("teacher_kind") != TEACHER_KIND
        ):
            raise ValueError("Invalid independent evidence cache")
        if cache_path is not None:
            constant = [t.constant_visible_assays(cpu) for t in teachers]
            if (
                cache.provenance.get("constant_visible_assays_by_teacher", [[] for _ in teachers])
                != constant
            ):
                raise ValueError(
                    "Cached evidence disagrees with constant visible panels; regenerate without --cache"
                )
        cache.save(dest / "paired_evidence.pt")
        with torch.no_grad():
            gains = torch.stack(
                [
                    torch.stack(
                        [t.assays[m].contributions(inp.x[m], donors).cpu() for m in cpu.modalities],
                        -1,
                    )
                    for t in teachers
                ]
            )
        atomic_save(
            {
                "donors": donors.cpu(),
                "delta_mse": gains,
                "modalities": list(cpu.modalities),
                "teacher_hashes": hashes,
            },
            dest / "molecular_contributions.pt",
        )
        seed_all(cfg["seed"] + 9999)
        model = GatorTrust(cpu, cache, student_kind=cfg["student_kind"], **cfg["student"]).to(
            device
        )
        init_hash = content_hash(model.state_dict())
        losses = train_student(model, inp, cfg)
        write_json(losses, dest / "training.json")
        student_binding = save_student(model, dest / "model.ckpt")
        clustering_state_hash = export(model, inp, dest, cfg, compact)
        meta = {
            "model_name": model.model_name,
            "student_kind": model.student_kind,
            "teacher_kind": TEACHER_KIND,
            "teacher_hashes": hashes,
            "teacher_source": "trained" if teacher_paths is None else "reused",
            "teacher_fit_schedules": [t.fit_schedule for t in teachers],
            "student_init_source": "random",
            "student_init_hash": init_hash,
            "student_hash": content_hash(model.state_dict()),
            "student_binding_hash": student_binding,
            "input_hash": cpu.fingerprint(),
            "evidence_hash": cache.fingerprint(),
            "evidence_coverage": model.evidence_coverage,
            "config_hash": content_hash(cfg),
            "compact": compact,
            "device": str(inp.coords.device),
            "risk_scale": model.risk_reference_scale.item(),
        }
        if cfg["clustering"]["n_domains"] is not None:
            meta["clustering_state_hash"] = clustering_state_hash
        write_json(meta, dest / "manifest.json")
        _write_status(dest, "COMPLETE", student_kind=model.student_kind)
        return meta
    except (Exception, KeyboardInterrupt) as ex:
        _write_status(
            dest, "INTERRUPTED" if isinstance(ex, KeyboardInterrupt) else "FAILED", error=str(ex)
        )
        raise


def load_run(run, device="cpu", target=None, checkpoint=None, *, checkpoint_risk_strength=None):
    """Load the field. An alternate checkpoint can declare its expected fine-tuning strength."""
    run = Path(run)
    if json.loads((run / "status.json").read_text()).get("status") != "COMPLETE":
        raise ValueError("Training run is incomplete")
    meta = json.loads((run / "manifest.json").read_text())
    cfg = configuration(run / "config.json", expected_hash=meta["config_hash"])
    runtime(cfg)
    if (
        meta.get("model_name") != cfg["model_name"]
        or meta.get("teacher_kind") != TEACHER_KIND
        or meta.get("student_kind") != cfg["student_kind"]
    ):
        raise ValueError("Training run uses another student architecture or configuration")
    cpu = FieldInputs.load(run / "inputs.pt")
    if (
        cpu.fingerprint() != meta["input_hash"]
        or resolve_field_kind(len(cpu.modalities), cfg["student_kind"]) != cfg["student_kind"]
    ):
        raise ValueError("Training inputs mismatch")
    cache = PairedEvidenceCache.load(run / "paired_evidence.pt", cpu, meta["teacher_hashes"])
    path = Path(checkpoint) if checkpoint is not None else run / "model.ckpt"
    primary = checkpoint is None or path.resolve() == (run / "model.ckpt").resolve()
    if checkpoint_risk_strength is not None:
        if primary:
            raise ValueError("A checkpoint risk strength requires an alternate student checkpoint")
        cfg["student"]["risk_strength"] = checkpoint_risk_strength
    ck = load_tensors(path)
    if (
        ck["schema"] != cfg["student_kind"]
        or ck["input_hash"] != meta["input_hash"]
        or ck["evidence_hash"] != cache.fingerprint()
        or ck["evidence_hash"] != meta["evidence_hash"]
        or ck["state_hash"] != content_hash(ck["state_dict"])
        or (primary and ck["state_hash"] != meta["student_hash"])
    ):
        raise ValueError("Checkpoint provenance mismatch")
    metadata = {k: v for k, v in ck.items() if k not in ("state_dict", "binding_hash")}
    if content_hash(metadata) != ck.get("binding_hash") or (
        primary and meta.get("student_binding_hash") != ck.get("binding_hash")
    ):
        raise ValueError("Checkpoint metadata checksum mismatch")
    if ck.get("student_options") != cfg["student"]:
        raise ValueError("Checkpoint student inference settings mismatch")
    if target is not None:
        target = FieldInputs.from_bundle(target).to("cpu")
        if cpu.dims != target.dims:
            raise ValueError("Transfer assay mismatch")
        if cpu.modalities != target.modalities:
            # The frozen encoders and the evidence columns use the training order.
            target = replace(
                target,
                x={m: target.x[m] for m in cpu.modalities},
                graph_mol={m: target.graph_mol[m] for m in cpu.modalities},
            )
        if cpu.feature_ids is not None:
            for name in cpu.modalities:
                if target.feature_ids is None or tuple(cpu.feature_ids[name]) != tuple(
                    target.feature_ids[name]
                ):
                    raise ValueError(f"Transfer feature IDs or column order mismatch for {name}")
        ts = [
            MolecularTeacher.load(run / f"teacher_{i}.ckpt", cpu, device)
            for i in range(len(meta["teacher_hashes"]))
        ]
        if [content_hash(t.state_dict()) for t in ts] != meta["teacher_hashes"]:
            raise ValueError("Transfer teacher hashes mismatch")
        cache = estimate_paired_evidence(
            ts,
            target,
            PairedEvidenceConfig(seed=cfg["seed"], **cfg["evidence"]),
            device,
        )
        cpu = target
    model = GatorTrust(
        cpu,
        cache,
        **cfg["student"],
        student_kind=cfg["student_kind"],
    )
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), cpu, cache, cfg


def predict_run(run, output, device="cpu"):
    run = Path(run)
    model, cpu, _, cfg = load_run(run, device)
    meta = json.loads((run / "manifest.json").read_text())
    compact = meta["compact"]
    replay = run if cfg["clustering"]["n_domains"] is not None else None
    if replay and not (run / "clustering_state.pt").is_file():
        raise ValueError("This run has no fitted clustering state")
    with reserve_output(output) as dest, TemporaryDirectory(dir=dest) as tmp:
        staged = Path(tmp)
        export(
            model,
            cpu.to(device),
            staged,
            cfg,
            compact=compact,
            replay=replay,
            expected_state_hash=meta.get("clustering_state_hash"),
        )
        if replay is None:
            original = np.load(run / "embeddings.npy", allow_pickle=False, mmap_mode="r")
            current = np.load(staged / "embeddings.npy", allow_pickle=False, mmap_mode="r")
            if not np.array_equal(original, current):
                raise ValueError("Recomputed embedding differs from the saved training embedding")
            del original, current
        for item in staged.iterdir():
            item.replace(dest / item.name)
