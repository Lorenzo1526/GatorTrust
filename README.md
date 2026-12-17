# GatorTrust

GatorTrust integrates **two to five spatial assays measured at the same spots**. For each spot it learns a joint embedding, estimates how much weight to give each assay and measures sensitivity to changes in molecular neighbors. You can train on a new tissue section without annotations. If you know the number of domains, you can also cluster the embeddings.

The public name is GatorTrust. The model class is [GatorTrustV2](gatortrust/v2/field.py). This repository contains the model, a synthetic data generator and tests. All training starts from the input data you provide.

[Input format](Data/README.md) · [Training settings](configs/README.md) · [Command-line interface](main.py) · [Python API](GatorTrust.py)

## Quick start

Use Python 3.11 or 3.12. Run these commands from the repository root. For CUDA, install a compatible PyTorch build in the virtual environment before installing the other requirements.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --demo 3 --output saved_results/example
```

The demo generates 144 spots in a temporary directory and uses [a short training schedule](configs/small.yaml) on CPU. It checks clustering against synthetic labels. Choose 2, 3, 4 or 5 assays with `--demo`. Give each run a new or empty output directory.

## Train on your own data

Start with **one processed AnnData file per assay**. Use unique spot IDs in `obs_names`, a numeric feature matrix in `X` and two spatial coordinates in `obsm["spatial"]` in at least one file. The [data guide](Data/README.md) describes how to prepare inputs and how to generate example files locally.

To learn embeddings without labels, replace the paths below with your own files.

```bash
python main.py \
  --modality RNA=Data/local/RNA.h5ad \
  --modality ADT=Data/local/ADT.h5ad \
  --dataset my_section --device auto \
  --output saved_results/my_section
```

Add another `--modality NAME=path.h5ad` for each extra assay. For example, the following command integrates RNA, ADT and ATAC and assigns six spatial domains.

```bash
python main.py \
  --modality RNA=Data/local/RNA.h5ad \
  --modality ADT=Data/local/ADT.h5ad \
  --modality ATAC=Data/local/ATAC.h5ad \
  --n-domains 6 --readout kmeans --seed 1 \
  --output saved_results/three_assays
```

- The number of files determines the assay count. The first file sets spot order. The order of the arguments determines the weight columns.
- Use `--device auto`, `cpu` or `cuda:0`. Automatic selection prefers CUDA when available. Some neighbor ranking runs on CPU.
- Use `--config path/to/settings.yaml` to override [training defaults](configs/README.md). Standard training uses 200 epochs per teacher and 200 student epochs.
- For clustering, choose `--readout kmeans`, `gmm_diag` or `gmm_tied` and set `--n-domains K`. Set `--readout-seed` to control clustering separately.
- For optional scoring, add `--reference path/to/labels.tsv`. K must equal the number of distinct nonblank labels. The program validates labels before fitting and uses them only for scoring.
- Run `python main.py --help` to list the supported options.

## Python API

The following example uses the same file format as the command-line interface. Run it in the repository root with a fresh output path.

```python
from pathlib import Path
import numpy as np
from GatorTrust import fit
from utils import load_modalities

inputs = load_modalities(
    ["RNA=Data/local/RNA.h5ad", "ADT=Data/local/ADT.h5ad"],
    dataset="my_section",
)
out = Path("saved_results/python_example")
record = fit(inputs, out, {"device": "cpu", "seed": 1})
embedding = np.load(out / "model/embeddings.npy")
assert embedding.shape[0] == record["spots"]
```

## Read and replay a run

| File | Contents |
|---|---|
| `spots.tsv` | Spot ID, optional domain, sensitivity score and one weight per assay |
| `model/embeddings.npy` | One embedding per spot, in the same order as the TSV |
| `model/fusion_weights.npy`, `model/risk_cvar.npy` | Modality weights and upper-tail sensitivity |
| `model/paired_evidence.pt` | Candidate edges, selections, eligibility masks and joint counts with prior mass |
| `model/molecular_contributions.pt` | Change in held-out feature prediction error when one donor's weight is removed |
| `model/inputs.pt`, `model/teacher_*.ckpt`, `model/model.ckpt` | Processed inputs and trained model states |
| `model/config.json`, `model/manifest.json`, `model/training.json` | Effective configuration, integrity checks and sampled student losses |
| `readout.pt`, `metrics.json` | Fitted clustering transform if requested and scores if a reference was supplied |
| `run.json` | Completion record, seeds, source and input hashes, environment and modality order |

A complete run has a top-level `run.json` with status `COMPLETE`. Keep the training directory intact. Replay validates saved artifacts and reuses the fitted readout on the original section.

```bash
python main.py --replay saved_results/example --device cpu \
  --output saved_results/example_replay
```

The replay writes a new `spots.tsv` and arrays under `prediction/`. Use the same device and software versions to check exact equality. Give the scorer the reference again if you want metrics. Load only trusted local bundles and checkpoints. These files can contain processed measurements and spot identifiers.

## How the model works

1. Each [molecular teacher](gatortrust/v2/molecular_teacher.py) uses one feature subset to weight nearby donors and predict another subset. A third subset measures donor contributions.
2. [Neighborhood evidence](gatortrust/v2/evidence.py) records which candidate pairs recur across dropout masks and independently fitted teachers. Joint selections capture agreement between assays.
3. The [spatial field student](gatortrust/v2/field.py) learns by reconstructing masked features. It adjusts modality weights using the upper tail of representation changes under alternative neighborhood weights. The score measures sensitivity to these perturbations. It has no calibration as a probability of biological error.
4. The [readout](gatortrust/readout.py) optionally clusters the learned embeddings. Spatial smoothing and coordinate augmentation are recorded separately from the embedding model.

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

The tests generate synthetic inputs locally and run on CPU. They cover two to five assays, spot alignment, optional labels, training, prediction and checkpoint checks.
