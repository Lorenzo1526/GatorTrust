"""Convert aligned spot-by-feature counts into GatorTrust input coordinates."""

import warnings

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd

MIN_SPOTS = 10
N_GENES = 3000
LIBRARY_SIZE = 10_000
ADT_PCS = 20
ATAC_LSI = 20


def _counts(matrix, assay):
    if matrix is None or len(matrix.shape) != 2 or matrix.dtype.kind not in "fiu":
        raise ValueError(f"{assay} requires a numeric count matrix")
    x = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    if (
        not np.isfinite(x.data).all()
        or (x.data < 0).any()
        or not np.equal(x.data, np.floor(x.data)).all()
    ):
        raise ValueError(
            f"{assay} requires nonnegative integer counts. Use --processed for reduced inputs."
        )
    x.sum_duplicates()
    x.eliminate_zeros()
    _check_libraries(x, assay)
    return x


def _check_libraries(x, assay):
    if np.any(np.diff(x.indptr) == 0):
        raise ValueError(
            f"{assay} contains a spot with zero retained counts. Check the aligned data."
        )


def _scaled_pca(x, components, seed, assay):
    import scanpy as sc

    if x.shape[0] <= components or x.shape[1] < components:
        raise ValueError(
            f"{assay} PCA needs more than {components} spots and at least "
            f"{components} retained features. For smaller panels use --processed."
        )
    dense = x.toarray() if sparse.issparse(x) else x
    scaled = sc.pp.scale(dense, zero_center=True, copy=True)
    pca = PCA(n_components=components, svd_solver="randomized", random_state=seed)
    return pca.fit_transform(scaled)


def _rna(x, n_pcs, seed):
    import anndata as ad
    import scanpy as sc

    keep = np.asarray(x.getnnz(axis=0)) >= MIN_SPOTS
    x = x[:, keep].tocsr()
    _check_libraries(x, "RNA after filtering")
    data = ad.AnnData(X=x)
    if data.n_vars > N_GENES:
        sc.pp.highly_variable_genes(data, flavor="seurat_v3", n_top_genes=N_GENES)
        hvg = data.var["highly_variable"].to_numpy()
        if int(hvg.sum()) != N_GENES:
            raise ValueError("Unexpected number of Seurat v3 highly variable genes")
    else:
        hvg = np.ones(data.n_vars, dtype=bool)
        if data.n_vars < N_GENES:
            warnings.warn(
                f"Only {data.n_vars} RNA genes pass the 10-spot filter. Using all eligible genes.",
                stacklevel=2,
            )
    # Normalize over all retained genes before restricting PCA to the selected genes.
    sc.pp.normalize_total(data, target_sum=LIBRARY_SIZE)
    sc.pp.log1p(data)
    return _scaled_pca(data.X[:, hvg], n_pcs, seed, "RNA"), dict(
        min_spots=MIN_SPOTS,
        eligible_genes=data.n_vars,
        selected_genes=int(hvg.sum()),
        selection="seurat_v3" if data.n_vars > N_GENES else "all_eligible",
        target_sum=LIBRARY_SIZE,
        reduction="PCA",
        components=n_pcs,
    )


def _adt(x, seed):
    # Per-spot CLR with log1p, including zero-count tags in the denominator.
    counts = x.toarray()
    geometric_mean = np.exp(np.log1p(counts).mean(axis=1, keepdims=True))
    clr = np.log1p(counts / geometric_mean)
    return _scaled_pca(clr, ADT_PCS, seed, "ADT"), dict(
        normalization="CLR",
        reduction="PCA",
        components=ADT_PCS,
    )


def _atac(x, seed):
    keep = np.asarray(x.sum(axis=0)).ravel() > 0
    x = x[:, keep]
    if min(x.shape) < ATAC_LSI + 1:
        raise ValueError("ATAC LSI needs at least 21 spots and 21 nonzero peaks")
    tf = x.multiply(1.0 / np.asarray(x.sum(axis=1)))
    idf = x.shape[0] / np.asarray(x.sum(axis=0)).ravel()
    weighted = normalize(tf.multiply(idf).tocsr(), norm="l1", axis=1)
    weighted.data = np.log1p(weighted.data * LIBRARY_SIZE)
    u, _, _ = randomized_svd(weighted, n_components=ATAC_LSI + 1, random_state=seed)
    # Standardize the 21 left singular coordinates within each spot, then drop LSI 1.
    sd = u.std(axis=1, ddof=1, keepdims=True)
    if np.any(sd == 0):
        raise ValueError("Undefined LSI coordinates for a constant spot")
    u = (u - u.mean(axis=1, keepdims=True)) / sd
    return u[:, 1:], dict(
        retained_peaks=int(keep.sum()),
        normalization="TF-IDF",
        norm="L1",
        multiplier=LIBRARY_SIZE,
        reduction="LSI",
        discarded=1,
        components=ATAC_LSI,
    )


def preprocess_counts(matrix, assay, modalities, seed=1):
    """Apply the RNA, ADT or ATAC protocol to one aligned matrix."""
    assay = assay.upper()
    names = {name.upper() for name in modalities}
    x = _counts(matrix, assay)
    if assay == "RNA":
        n_pcs = 100 if "ADT" in names else 50
        values, info = _rna(x, n_pcs, seed)
    elif assay == "ADT":
        values, info = _adt(x, seed)
    elif assay == "ATAC":
        values, info = _atac(x, seed)
    else:
        raise ValueError("Raw inputs support RNA, ADT and ATAC. Use --processed for other assays.")
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite reduced values for {assay}")
    info.update(seed=seed, input_features=matrix.shape[1])
    first = 2 if assay == "ATAC" else 1
    columns = tuple(
        f"{assay}_{info['reduction']}_{j}" for j in range(first, first + values.shape[1])
    )
    return np.ascontiguousarray(values, dtype=np.float32), columns, info
