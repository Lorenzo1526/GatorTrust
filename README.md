# GatorTrust

GatorTrust integrates two to five spatial assays measured at the same spots. It learns a joint embedding, a weight for each assay and a sensitivity score for each spot. Spatial domains are identified with the R package **mclust**. The package trains on your own data and includes a synthetic example.

[Data preparation](Data/README.md) · [Model settings](configs/README.md) · [Default configuration](configs/default.yaml) · [Python API](GatorTrust.py)

## Installation

Use Python 3.12.16 and PyTorch 2.4.1. Run the commands from the repository root. For GPU training, install the appropriate PyTorch 2.4.1 build for your CUDA runtime in the virtual environment first.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For spatial domains, install R and make `Rscript` available. The tested environment used R 4.3.3 and mclust 6.1.1. To install the R package and check its version, run

```bash
Rscript --vanilla -e 'install.packages("mclust", repos="https://cloud.r-project.org")'
Rscript --vanilla -e 'print(packageVersion("mclust"))'
```

Use `--rscript /path/to/Rscript` to select another installation. Neural training can use CUDA. Preprocessing and mclust run on CPU.

## Try the model

```bash
python main.py --demo 2 --output saved_results/example
```

The demo generates processed synthetic assays for 144 spots and a separate annotation file. It runs the default training schedule on CPU. Choose 2, 3, 4 or 5 assays. For a quick installation check, add `--teacher-epochs 2 --student-epochs 3`. Use a new or empty output directory for every run.

## Train on your own tissue section

Supply one AnnData file per assay with shared spot identifiers. At least one file must contain coordinates in `obsm["spatial"]`. The default input is raw counts in `X`. Use `--counts-layer counts` to select `layers["counts"]` in each file.

```bash
python main.py \
  --modality RNA=Data/local/RNA.h5ad \
  --modality ADT=Data/local/ADT.h5ad \
  --output saved_results/rna_adt
```

For RNA and ATAC with a separate annotation file, run

```bash
python main.py \
  --modality RNA=Data/local/RNA.h5ad \
  --modality ATAC=Data/local/ATAC.h5ad \
  --reference Data/local/labels.tsv \
  --output saved_results/rna_atac
```

- By default GatorTrust reads `obs["annotation"]`. Use `--annotation-key` for another column or `--reference` for a separate file. The number of distinct nonmissing domains determines K. An explicit K must agree with the annotations.
- Without annotations, supply `--n-domains K` for clustering or omit it for embeddings and weights only. Clustering requires at least two domains and fewer domains than spots.
- For two to five preprocessed assays, use `--processed` and one `--modality NAME=FILE.h5ad` per assay. The first file sets the spot order. The argument order sets the modality weight order.
- Use `--device auto`, `cpu` or `cuda:0`. With `auto` the program selects an available CUDA device or uses CPU. The default seed is 1. Use `--config` for YAML or JSON overrides and `python main.py --help` for all options.

## Python API

```python
from GatorTrust import fit
from utils import load_section

inputs, annotation, preprocessing = load_section(
    [
        "RNA=Data/local/RNA.h5ad",
        "ADT=Data/local/ADT.h5ad",
    ]
)
record = fit(
    inputs, "saved_results/python", reference=annotation, origin={"preprocessing": preprocessing}
)
print(record["model_name"], record["K"])
```

## Training and domain identification

1. Each [teacher](gatortrust/model/molecular_teacher.py) uses visible features to weight spatial neighbors and predict masked molecular features. Independent fits and repeated dropout masks capture variation in neighbor selection.
2. The [evidence estimator](gatortrust/model/evidence.py) records recurrent selections. The [student](gatortrust/model/field.py) learns to reconstruct masked features and adjusts assay weights using the upper tail of neighborhood perturbations. Sensitivity quantifies changes under these perturbations.
3. After training, [mclust](gatortrust/evaluate/fitted.py) fits the joint embedding with K fixed. The package selects the covariance model at that K. Spot labels are excluded from both training losses and from the clustering input. They supply the domain count and the optional evaluation scores.

## Outputs and replay

| File | Contents |
|---|---|
| `spots.tsv` | Spot ID, optional domain, sensitivity and assay weights |
| `model/embeddings.npy`, `model/fusion_weights.npy`, `model/risk_cvar.npy` | Joint coordinates, assay weights and sensitivity scores in spot order |
| `model/inputs.pt`, `model/teacher_*.ckpt`, `model/model.ckpt` | Processed inputs, teacher states and student state |
| `model/paired_evidence.pt`, `model/molecular_contributions.pt` | Neighborhood evidence and feature prediction contributions |
| `model/config.json`, `model/manifest.json`, `model/training.json` | Effective settings, integrity checks and sampled student losses |
| `model/clusterer.rds`, `model/clustering_state.pt`, `model/predicted_labels.txt` | Fitted mclust object, verified state and domain IDs when clustering was requested |
| `metrics.json` | Scores for spots with valid reference labels, if provided |
| `run.json` | Status, model name, preprocessing details, seeds, software and hashes |

Keep a completed run intact. Replay recomputes the original embedding and checks it against the saved state before reusing the domain labels. Use the same device and software environment for exact replay. If embeddings differ, replay stops. Load only trusted model files.

```bash
python main.py --replay saved_results/example --device cpu \
  --output saved_results/example_replay
```

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

Tests use synthetic data and require R with mclust for end-to-end clustering checks.
