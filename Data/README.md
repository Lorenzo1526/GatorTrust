# Spatial assay inputs

Use a distinct AnnData file for each assay. All files must contain the same spot identifiers in `obs_names`. The loader checks uniqueness, puts the spots in the order of the first file and checks agreement of any shared coordinates. Supply two numeric coordinates per spot in `obsm["spatial"]` in at least one file. Feature names must be unique within each assay.

## Raw counts

Use assay names `RNA`, `ADT` and `ATAC`. Put nonnegative integer counts in `X` or specify a shared layer name with `--counts-layer`. Remove empty spots consistently across files. Do not pass normalized or log-transformed values as counts.

| Assay | Default transformation | Output |
|---|---|---|
| RNA | Keep genes detected in at least 10 spots. Select 3,000 highly variable genes from counts with Seurat v3. Normalize each spot to 10,000 over all retained genes and apply log1p. Scale each selected gene before PCA. | 100 PCs with ADT, 50 PCs with ATAC alone |
| ADT | Apply per-spot centered log-ratio normalization, scale each tag and perform PCA. | First 20 PCs |
| ATAC | Remove zero-count peaks. Apply TF–IDF, normalize each row to unit L1 norm, multiply by 10,000 and apply log1p. Standardize the first 21 left singular coordinates within each spot and drop the first. | LSI components 2–21 |

When RNA, ADT and ATAC are all supplied, the RNA input uses 100 PCs. If fewer than 3,000 genes pass the detection filter, the loader warns and retains all eligible genes. PCA requires more spots than requested components and at least as many features. ATAC requires at least 21 spots and 21 nonzero peaks. If those dimensions are unavailable, supply suitable precomputed features with `--processed`.

The [preprocessing code](../gatortrust/preprocessing.py) uses the geometric mean of one plus the tag counts in each spot as the CLR divisor. It computes the inverse peak weight as the number of spots divided by the peak's total count.

## Precomputed features

Use `--processed` when all files already have reduced features in `X`. Supply two to five assays with at least three features per assay. For additional assay types, prepare all feature matrices externally. Choose distinct names beginning with a letter and containing letters, digits, underscores or hyphens.

## Annotations

The default column is `obs["annotation"]`. Supply it in one file or consistently across files. Missing entries and blanks stay in training and are excluded from the class count and scoring. Only categories present in the data count toward K. If all annotations are missing, supply an explicit K or run without clustering. Convert placeholder class names that represent missing values to blanks before running.

An external `--reference` takes precedence over annotation columns. A UTF-8 TSV must have the header `spot_id` and `label`, with one row per input spot. A reference NPZ must contain aligned arrays named `spot_ids`, `truth` and a Boolean `valid` mask.

## Synthetic files

```bash
python Data/simulate.py --seed 7 --output Data/local/example
python main.py --processed \
  --modality RNA=Data/local/example/RNA.h5ad \
  --modality ADT=Data/local/example/ADT.h5ad \
  --reference Data/local/example/labels.tsv \
  --device cpu --output saved_results/paired
```

The [generator](simulate.py) creates five processed assays, each with its own row order, and separate labels for three synthetic domains.
