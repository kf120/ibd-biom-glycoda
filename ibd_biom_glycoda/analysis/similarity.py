"""
@author: Kostis Flevaris
"""

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_score

from ibd_biom_glycoda.data.transformations import (
    apply_clr_transformation,
    residualize_coda,
)

BetaDiversityResults = dict[str, tuple[pd.DataFrame, pd.DataFrame]]


@dataclass(frozen=True)
class SimilarityRepresentations:
    """Validated representations used by the global similarity analysis.

    Attributes
    ----------
    closed_percentages : pandas.DataFrame
        Metadata and strictly positive glycan percentages closed to the
        requested total.
    clr : pandas.DataFrame
        Metadata and deterministic CLR coordinates. Each feature row sums to
        zero within numerical tolerance.
    percentage_residualized : pandas.DataFrame
        Closed-percentage features residualized on the declared covariates.
    clr_residualized : pandas.DataFrame
        CLR coordinates residualized on the same declared covariates.
    contract_summary : pandas.DataFrame
        Compact validation record for the analyzed samples and features.
    """

    closed_percentages: pd.DataFrame
    clr: pd.DataFrame
    percentage_residualized: pd.DataFrame
    clr_residualized: pd.DataFrame
    contract_summary: pd.DataFrame


@dataclass(frozen=True)
class GeometryComparison:
    """Matched percentage and CLR ordination results for one diagnostic comparison."""

    metrics: pd.DataFrame
    percentage_ordination: BetaDiversityResults
    clr_ordination: BetaDiversityResults


@dataclass(frozen=True)
class AdjustedDispersionResult:
    """Conditional residual-spread inference and descriptive group summaries."""

    inference: pd.Series
    groups: pd.DataFrame


def _validate_similarity_frame(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    covariates: Sequence[str],
    *,
    closure_total: float,
    closure_atol: float,
) -> pd.DataFrame:
    """Validate sample identity, metadata, and closed-composition semantics."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if not frame.index.is_unique:
        raise ValueError("frame must have a unique sample index")
    if not feature_cols:
        raise ValueError("feature_cols cannot be empty")
    if not covariates:
        raise ValueError("residualization covariates cannot be empty")
    if len(set(feature_cols)) != len(feature_cols):
        raise ValueError("feature_cols must contain unique feature names")
    if closure_total <= 0:
        raise ValueError("closure_total must be positive")
    if closure_atol <= 0:
        raise ValueError("closure_atol must be positive")

    required = [*feature_cols, *covariates]
    missing_columns = [column for column in required if column not in frame]
    if missing_columns:
        raise KeyError(f"frame is missing columns: {missing_columns}")
    if frame[list(covariates)].isna().any().any():
        raise ValueError("residualization covariates cannot contain missing values")

    values = frame.loc[:, feature_cols].astype(float)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("compositional features must contain only finite values")
    if not (values > 0).all().all():
        raise ValueError("deterministic CLR requires strictly positive features")

    row_sums = values.sum(axis=1)
    if not np.allclose(row_sums, closure_total, rtol=0.0, atol=closure_atol):
        maximum_error = float(np.abs(row_sums - closure_total).max())
        raise ValueError(
            f"compositional rows must sum to {closure_total}; "
            f"maximum absolute error is {maximum_error:.3g}"
        )
    return values


def prepare_similarity_representations(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    residualization_covariates: Sequence[str],
    closure_total: float = 100.0,
    closure_atol: float = 1e-8,
    clr_atol: float = 1e-10,
    random_state: int = 42,
) -> SimilarityRepresentations:
    """Prepare validated percentage and deterministic CLR representations.

    Parameters
    ----------
    frame : pandas.DataFrame
        One row per uniquely indexed sample, containing metadata and positive
        compositional features already closed to ``closure_total``.
    feature_cols : sequence of str
        Ordered identities of the compositional glycan features.
    residualization_covariates : sequence of str
        Metadata columns removed from both representations before descriptive
        cohort-specific ordination.
    closure_total : float, default=100
        Required row total for the percentage representation.
    closure_atol : float, default=1e-8
        Absolute tolerance for the closure invariant.
    clr_atol : float, default=1e-10
        Absolute tolerance for the CLR zero-sum invariant.
    random_state : int, default=42
        Explicit random-state contract. Deterministic CLR does not draw noise.

    Returns
    -------
    SimilarityRepresentations
        Validated original, CLR, residualized, and audit representations with
        sample and feature identities preserved.
    """
    features = list(feature_cols)
    covariates = list(residualization_covariates)
    if clr_atol <= 0:
        raise ValueError("clr_atol must be positive")
    values = _validate_similarity_frame(
        frame,
        features,
        covariates,
        closure_total=closure_total,
        closure_atol=closure_atol,
    )

    clr_values = apply_clr_transformation(
        values,
        group1=frame.index.tolist(),
        group2=[],
        gamma=0.0,
        custom_scale=None,
        random_state=random_state,
    )
    clr_row_sums = clr_values.sum(axis=1)
    if not np.allclose(clr_row_sums, 0.0, rtol=0.0, atol=clr_atol):
        maximum_error = float(np.abs(clr_row_sums).max())
        raise ValueError(
            "CLR coordinates must sum to zero within each sample; "
            f"maximum absolute error is {maximum_error:.3g}"
        )

    closed_frame = frame.copy()
    closed_frame[features] = values
    clr_frame = frame.copy()
    clr_frame[features] = clr_values
    percentage_residualized = frame.copy()
    percentage_residualized[features] = residualize_coda(
        values,
        frame[covariates],
        covariates=covariates,
    )
    clr_residualized = clr_frame.copy()
    clr_residualized[features] = residualize_coda(
        clr_values,
        frame[covariates],
        covariates=covariates,
    )

    row_sums = values.sum(axis=1)
    contract_summary = pd.DataFrame(
        {
            "Check": [
                "Analyzed samples",
                "Analyzed glycan peaks",
                "Minimum peak percentage",
                "Maximum absolute closure error",
                "Maximum absolute CLR row sum",
            ],
            "Value": [
                len(values),
                len(features),
                values.min().min(),
                np.abs(row_sums - closure_total).max(),
                np.abs(clr_row_sums).max(),
            ],
        }
    )
    return SimilarityRepresentations(
        closed_percentages=closed_frame,
        clr=clr_frame,
        percentage_residualized=percentage_residualized,
        clr_residualized=clr_residualized,
        contract_summary=contract_summary,
    )


def _aligned_inputs(
    coordinates: pd.DataFrame | np.ndarray,
    metadata: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Validate and align multivariate coordinates with sample metadata."""
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pandas DataFrame")

    if isinstance(coordinates, pd.DataFrame):
        if not coordinates.index.is_unique or not metadata.index.is_unique:
            raise ValueError("coordinates and metadata must have unique sample indices")
        missing = coordinates.index.difference(metadata.index)
        if not missing.empty:
            raise ValueError(f"metadata is missing {len(missing)} coordinate samples")
        aligned_metadata = metadata.loc[coordinates.index].copy()
        values = coordinates.to_numpy(dtype=float)
    else:
        values = np.asarray(coordinates, dtype=float)
        aligned_metadata = metadata.copy()

    if values.ndim != 2:
        raise ValueError(
            f"coordinates must be two-dimensional, got shape {values.shape}"
        )
    if values.shape[0] != len(aligned_metadata):
        raise ValueError(
            "coordinates and metadata must contain the same number of samples: "
            f"{values.shape[0]} != {len(aligned_metadata)}"
        )
    if not np.isfinite(values).all():
        raise ValueError("coordinates must contain only finite values")
    return values, aligned_metadata


def _encode_columns(metadata: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Encode numeric and categorical columns without an intercept."""
    missing_columns = [column for column in columns if column not in metadata]
    if missing_columns:
        raise KeyError(f"metadata is missing columns: {missing_columns}")

    encoded = []
    for column in columns:
        series = metadata[column]
        if series.isna().any():
            raise ValueError(f"metadata column {column!r} contains missing values")
        if pd.api.types.is_numeric_dtype(series.dtype):
            encoded.append(series.to_numpy(dtype=float)[:, None])
        else:
            dummies = pd.get_dummies(
                series.astype("category"),
                prefix=column,
                drop_first=True,
                dtype=float,
            )
            encoded.append(dummies.to_numpy(dtype=float))

    if not encoded:
        return np.empty((len(metadata), 0), dtype=float)
    return np.column_stack(encoded)


def _permutation_order(
    block_codes: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return row indices independently permuted within each block."""
    order = np.arange(len(block_codes))
    for block in np.unique(block_codes):
        positions = np.flatnonzero(block_codes == block)
        order[positions] = rng.permutation(positions)
    return order


def _term_statistic(
    response: np.ndarray,
    reduced_basis: np.ndarray,
    term_basis: np.ndarray,
    df_term: int,
    df_residual: int,
) -> tuple[float, float, float]:
    """Calculate a partial multivariate pseudo-F from orthogonal bases."""
    term_ss = float(np.square(term_basis.T @ response).sum())
    fitted_ss = float(np.square(reduced_basis.T @ response).sum()) + term_ss
    residual_ss = max(float(np.square(response).sum()) - fitted_ss, 0.0)
    denominator = residual_ss / df_residual
    pseudo_f = np.inf if denominator == 0.0 else (term_ss / df_term) / denominator
    partial_r2 = term_ss / (term_ss + residual_ss) if term_ss + residual_ss else 0.0
    return pseudo_f, partial_r2, residual_ss


def freedman_lane_permanova(
    coordinates: pd.DataFrame | np.ndarray,
    metadata: pd.DataFrame,
    *,
    term: str,
    covariates: list[str],
    blocks: str,
    n_permutations: int = 999,
    random_state: int | np.random.Generator = 42,
) -> dict[str, float | int]:
    """Test a partial multivariate effect with blocked Freedman--Lane permutations.

    Euclidean coordinates are used directly. Passing deterministic CLR
    coordinates therefore gives the exact Aitchison-distance pseudo-F without
    constructing a large square distance matrix.

    Parameters
    ----------
    coordinates : pandas.DataFrame or numpy.ndarray
        Sample-by-feature Euclidean coordinates.
    metadata : pandas.DataFrame
        Sample metadata containing the tested term, covariates, and blocks.
    term : str
        Metadata column whose adjusted multivariate effect is tested.
    covariates : list of str
        Columns included in both the reduced and full models.
    blocks : str
        Column restricting residual permutations to exchangeable strata.
    n_permutations : int, default=999
        Number of residual permutations.
    random_state : int or numpy.random.Generator, default=42
        Reproducible permutation generator.

    Returns
    -------
    dict
        Pseudo-F, partial R-squared, permutation p-value, degrees of freedom,
        and permutation resolution.
    """
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1")

    response, metadata = _aligned_inputs(coordinates, metadata)
    required = [term, blocks, *covariates]
    missing_columns = [column for column in required if column not in metadata]
    if missing_columns:
        raise KeyError(f"metadata is missing columns: {missing_columns}")
    if metadata[blocks].isna().any():
        raise ValueError(f"permutation block {blocks!r} contains missing values")

    reduced_columns = list(dict.fromkeys(covariates))
    reduced = np.column_stack(
        [np.ones(len(metadata)), _encode_columns(metadata, reduced_columns)]
    )
    term_matrix = _encode_columns(metadata, [term])
    full = np.column_stack([reduced, term_matrix])

    rank_reduced = np.linalg.matrix_rank(reduced)
    rank_full = np.linalg.matrix_rank(full)
    if rank_reduced != reduced.shape[1]:
        raise ValueError("reduced design matrix is rank deficient")
    df_term = rank_full - rank_reduced
    df_residual = len(metadata) - rank_full
    if df_term < 1:
        raise ValueError(f"term {term!r} adds no estimable degrees of freedom")
    if df_residual < 1:
        raise ValueError("full model has no residual degrees of freedom")

    reduced_basis = np.linalg.qr(reduced, mode="reduced")[0]
    residualized_term = term_matrix - reduced_basis @ (reduced_basis.T @ term_matrix)
    term_basis = np.linalg.qr(residualized_term, mode="reduced")[0][:, :df_term]

    observed_f, partial_r2, _ = _term_statistic(
        response,
        reduced_basis,
        term_basis,
        df_term,
        df_residual,
    )
    reduced_fitted = reduced_basis @ (reduced_basis.T @ response)
    reduced_residuals = response - reduced_fitted

    block_codes = pd.factorize(metadata[blocks], sort=True)[0]
    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    exceedances = 0
    for _ in range(n_permutations):
        order = _permutation_order(block_codes, rng)
        permuted_response = reduced_fitted + reduced_residuals[order]
        permuted_f, _, _ = _term_statistic(
            permuted_response,
            reduced_basis,
            term_basis,
            df_term,
            df_residual,
        )
        exceedances += int(permuted_f >= observed_f - 1e-12)

    return {
        "pseudo_f": observed_f,
        "partial_r2": partial_r2,
        "p_value": (exceedances + 1) / (n_permutations + 1),
        "df_term": df_term,
        "df_residual": df_residual,
        "n_permutations": n_permutations,
        "p_resolution": 1 / (n_permutations + 1),
    }


def _dispersion_f(coordinates: np.ndarray, labels: np.ndarray) -> float:
    """Calculate the centroid-based PERMDISP F statistic."""
    unique_labels = np.unique(labels)
    distances = np.empty(len(labels), dtype=float)
    for label in unique_labels:
        mask = labels == label
        centroid = coordinates[mask].mean(axis=0)
        distances[mask] = np.linalg.norm(coordinates[mask] - centroid, axis=1)

    grand_mean = distances.mean()
    between_ss = sum(
        np.count_nonzero(labels == label)
        * (distances[labels == label].mean() - grand_mean) ** 2
        for label in unique_labels
    )
    within_ss = sum(
        np.square(distances[labels == label] - distances[labels == label].mean()).sum()
        for label in unique_labels
    )
    df_between = len(unique_labels) - 1
    df_within = len(labels) - len(unique_labels)
    denominator = within_ss / df_within
    return np.inf if denominator == 0.0 else (between_ss / df_between) / denominator


def blocked_permdisp(
    coordinates: pd.DataFrame | np.ndarray,
    metadata: pd.DataFrame,
    *,
    group: str,
    blocks: str,
    n_permutations: int = 999,
    random_state: int | np.random.Generator = 42,
) -> dict[str, float | int]:
    """Test centroid dispersion differences with labels permuted within blocks.

    Parameters
    ----------
    coordinates : pandas.DataFrame or numpy.ndarray
        Sample-by-feature Euclidean coordinates.
    metadata : pandas.DataFrame
        Sample metadata containing group and block columns.
    group : str
        Column defining the groups whose dispersions are compared.
    blocks : str
        Column restricting label permutations to exchangeable strata.
    n_permutations : int, default=999
        Number of restricted label permutations.
    random_state : int or numpy.random.Generator, default=42
        Reproducible permutation generator.

    Returns
    -------
    dict
        PERMDISP F, permutation p-value, degrees of freedom, and resolution.
    """
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1")

    values, metadata = _aligned_inputs(coordinates, metadata)
    missing_columns = [column for column in [group, blocks] if column not in metadata]
    if missing_columns:
        raise KeyError(f"metadata is missing columns: {missing_columns}")
    if metadata[[group, blocks]].isna().any().any():
        raise ValueError(
            "PERMDISP group and block columns cannot contain missing values"
        )

    labels = metadata[group].astype(str).to_numpy()
    unique_labels, counts = np.unique(labels, return_counts=True)
    if len(unique_labels) < 2:
        raise ValueError(f"group {group!r} must contain at least two levels")
    if np.any(counts < 2):
        raise ValueError("each PERMDISP group must contain at least two samples")
    if len(labels) - len(unique_labels) < 1:
        raise ValueError("PERMDISP has no within-group degrees of freedom")

    observed_f = _dispersion_f(values, labels)
    block_codes = pd.factorize(metadata[blocks], sort=True)[0]
    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    exceedances = 0
    for _ in range(n_permutations):
        order = _permutation_order(block_codes, rng)
        permuted_f = _dispersion_f(values, labels[order])
        exceedances += int(permuted_f >= observed_f - 1e-12)

    return {
        "f_statistic": observed_f,
        "p_value": (exceedances + 1) / (n_permutations + 1),
        "df_between": len(unique_labels) - 1,
        "df_within": len(labels) - len(unique_labels),
        "n_permutations": n_permutations,
        "p_resolution": 1 / (n_permutations + 1),
    }


def compute_dunn_index(
    distance_matrix: np.ndarray,
    labels: Sequence[object] | np.ndarray,
) -> float:
    """Compute the Dunn index for cluster validation.

    The Dunn index is defined as the ratio of the minimum inter-cluster
    separation to the maximum intra-cluster diameter. Higher values indicate
    better separated and tighter clusters.

    Parameters
    ----------
    distance_matrix : np.ndarray
        Square (N, N) distance matrix between points.
    labels : array-like
        Cluster labels for each of the N points.

    Returns
    -------
    float
        Dunn index value. Returns ``np.nan`` if computation is not possible
        (for example, fewer than two clusters).
    """
    distances = np.asarray(distance_matrix, dtype=float)
    label_values = np.asarray(labels)
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError("distance_matrix must be square")
    if len(label_values) != len(distances):
        raise ValueError("labels must match the distance-matrix sample count")

    unique = np.unique(label_values)
    intra = []
    inter = []

    for index, label_i in enumerate(unique):
        indices_i = np.where(label_values == label_i)[0]
        if indices_i.size > 1:
            intra.append(distances[np.ix_(indices_i, indices_i)].max())
        else:
            intra.append(0.0)

        for label_j in unique[index + 1 :]:
            indices_j = np.where(label_values == label_j)[0]
            inter.append(distances[np.ix_(indices_i, indices_j)].min())

    if not intra or not inter:
        return np.nan

    maximum_diameter = max(intra)
    minimum_separation = min(inter)
    return (
        np.inf
        if maximum_diameter == 0
        else float(minimum_separation / maximum_diameter)
    )


def generate_beta_diversity_pca_results(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    stratify_col: str = "Cohort",
    cluster_col: str = "DISEASE",
    cohort_order: Sequence[str] | None = None,
) -> BetaDiversityResults:
    """Compute classical MDS coordinates and clustering metrics per stratum.

    This function performs classical multidimensional scaling (equivalent to
    PCA on a double-centered distance matrix) on the Euclidean distances of
    the provided feature columns. It returns PCA-like coordinates and
    clustering metrics (Dunn index and silhouette) for each stratum of the
    supplied ``stratify_col``.

    Parameters
    ----------
    frame : pandas.DataFrame
        Input dataframe containing feature columns and grouping variables.
    feature_cols : list of str
        Names of columns in ``df`` to use for distance computation.
    stratify_col : str, default 'Cohort'
        Column name used to split the dataframe into strata.
    cluster_col : str, default 'DISEASE'
        Column name used for labeling/clustering within each stratum.
    cohort_order : list of str, optional
        If provided, order the returned results (and downstream printing)
        according to this sequence of strata names.

    Returns
    -------
    dict
        Mapping from stratum name -> tuple of
        (pca_df, metrics_df). ``pca_df`` contains columns ``Dim1``, ``Dim2``,
        the cluster label column, and explained variance for the first two
        dimensions. ``metrics_df`` contains simple clustering metrics for the
        stratum.
    """
    features = list(feature_cols)
    required = [*features, stratify_col, cluster_col]
    missing_columns = [column for column in required if column not in frame]
    if missing_columns:
        raise KeyError(f"frame is missing columns: {missing_columns}")

    results: BetaDiversityResults = {}
    for stratum_name, stratum_frame in frame.groupby(stratify_col):
        coordinates = stratum_frame[features].to_numpy(dtype=float)
        distances = squareform(pdist(coordinates, metric="euclidean"))

        # Classical MDS via double centering.
        sample_count = distances.shape[0]
        centering = (
            np.eye(sample_count) - np.ones((sample_count, sample_count)) / sample_count
        )
        gram_matrix = -0.5 * centering.dot(distances**2).dot(centering)

        eigenvalues, eigenvectors = np.linalg.eigh(gram_matrix)

        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        ordination = eigenvectors[:, :2] * np.sqrt(eigenvalues[:2])
        explained = eigenvalues / eigenvalues.sum()

        ordination_frame = pd.DataFrame(
            ordination,
            index=stratum_frame.index,
            columns=["Dim1", "Dim2"],
        )
        ordination_frame[cluster_col] = stratum_frame[cluster_col]
        ordination_frame["Explained_Var1"] = explained[0]
        ordination_frame["Explained_Var2"] = explained[1]

        labels = stratum_frame[cluster_col].to_numpy()
        silhouette = silhouette_score(distances, labels, metric="precomputed")
        dunn = compute_dunn_index(distances, labels)

        metrics_frame = pd.DataFrame(
            {
                stratify_col: [stratum_name],
                "Dunn index": [round(dunn, 3)],
                "Mean silhouette width": [round(silhouette, 3)],
            }
        )

        results[stratum_name] = (ordination_frame, metrics_frame)

    if cohort_order is not None:
        ordered: BetaDiversityResults = OrderedDict()
        for name in cohort_order:
            if name in results:
                ordered[name] = results[name]
        for name, value in results.items():
            if name not in ordered:
                ordered[name] = value
        return ordered

    return results


def _collect_geometry_metrics(
    diagnostic_comparison: str,
    representation: str,
    results: BetaDiversityResults,
) -> pd.DataFrame:
    """Collect cohort-level clustering metrics with explicit semantics."""
    metrics = pd.concat(
        [cohort_metrics for _, cohort_metrics in results.values()],
        ignore_index=True,
    )
    metrics.insert(0, "Representation", representation)
    metrics.insert(0, "Diagnostic comparison", diagnostic_comparison)
    return metrics


def compare_similarity_geometries(
    representations: SimilarityRepresentations,
    feature_cols: Sequence[str],
    *,
    diagnostic_comparison: str,
    stratify_col: str,
    cluster_col: str,
    stratum_order: Sequence[str],
) -> GeometryComparison:
    """Compare matched percentage and Aitchison descriptive geometries.

    Parameters
    ----------
    representations : SimilarityRepresentations
        Validated representations for one explicitly defined diagnostic comparison.
    feature_cols : sequence of str
        Ordered feature identities used in both representations.
    diagnostic_comparison : str
        Human-readable diagnostic comparison definition recorded in the metric output.
    stratify_col : str
        Metadata column defining separate ordination strata.
    cluster_col : str
        Metadata column defining the labels used for descriptive metrics.
    stratum_order : sequence of str
        Required display order of the strata.

    Returns
    -------
    GeometryComparison
        Matched metric table and both sets of cohort ordination results.
    """
    features = list(feature_cols)
    strata = list(stratum_order)
    percentage_results = generate_beta_diversity_pca_results(
        representations.percentage_residualized,
        features,
        stratify_col=stratify_col,
        cluster_col=cluster_col,
        cohort_order=strata,
    )
    clr_results = generate_beta_diversity_pca_results(
        representations.clr_residualized,
        features,
        stratify_col=stratify_col,
        cluster_col=cluster_col,
        cohort_order=strata,
    )
    metrics = pd.concat(
        [
            _collect_geometry_metrics(
                diagnostic_comparison,
                "TA",
                percentage_results,
            ),
            _collect_geometry_metrics(
                diagnostic_comparison,
                "Deterministic CLR (Aitchison)",
                clr_results,
            ),
        ],
        ignore_index=True,
    )
    return GeometryComparison(
        metrics=metrics,
        percentage_ordination=percentage_results,
        clr_ordination=clr_results,
    )


def run_global_similarity_inference(
    representations: SimilarityRepresentations,
    feature_cols: Sequence[str],
    *,
    diagnostic_comparison: str,
    term: str,
    covariates: Sequence[str],
    blocks: str,
    n_permutations: int = 999,
    random_state: int = 42,
) -> pd.Series:
    """Run adjusted PERMANOVA and matching blocked PERMDISP on CLR data.

    Parameters
    ----------
    representations : SimilarityRepresentations
        Validated deterministic CLR representation for one diagnostic comparison.
    feature_cols : sequence of str
        Ordered CLR feature identities defining Aitchison geometry.
    diagnostic_comparison : str
        Human-readable diagnostic comparison definition recorded in the output.
    term : str
        Metadata column whose adjusted global effect is tested.
    covariates : sequence of str
        Reduced-model covariates, including the blocking variable when it is
        also an adjustment factor.
    blocks : str
        Metadata column restricting exchangeability for both tests.
    n_permutations : int, default=999
        Number of blocked permutations.
    random_state : int, default=42
        Reproducible permutation seed.

    Returns
    -------
    pandas.Series
        Complete inferential record, including effect magnitude, test
        statistics, degrees of freedom, p-values, and permutation resolution.
    """
    clr_frame = representations.clr
    features = list(feature_cols)
    permanova = freedman_lane_permanova(
        clr_frame[features],
        clr_frame,
        term=term,
        covariates=list(covariates),
        blocks=blocks,
        n_permutations=n_permutations,
        random_state=random_state,
    )
    permdisp = blocked_permdisp(
        clr_frame[features],
        clr_frame,
        group=term,
        blocks=blocks,
        n_permutations=n_permutations,
        random_state=random_state,
    )
    return pd.Series(
        {
            "Diagnostic comparison": diagnostic_comparison,
            "PERMANOVA pseudo-F": permanova["pseudo_f"],
            "Disease partial R2": permanova["partial_r2"],
            "PERMANOVA df": (f"{permanova['df_term']}, {permanova['df_residual']}"),
            "PERMANOVA p": permanova["p_value"],
            "PERMDISP F": permdisp["f_statistic"],
            "PERMDISP df": (f"{permdisp['df_between']}, {permdisp['df_within']}"),
            "PERMDISP p": permdisp["p_value"],
            "Permutations": permanova["n_permutations"],
            "p-value resolution": permanova["p_resolution"],
        }
    )


def _sensitivity_design(
    metadata: pd.DataFrame, term: str, covariates: Sequence[str]
) -> tuple[np.ndarray, int]:
    if term in covariates or len(set(covariates)) != len(covariates):
        raise ValueError("covariates must be unique and exclude the tested term")
    reduced = np.column_stack(
        [np.ones(len(metadata)), _encode_columns(metadata, list(covariates))]
    )
    term_values = metadata[[term]].astype({term: "category"})
    tested = _encode_columns(term_values, [term])
    if tested.shape[1] == 0:
        raise ValueError(f"term {term!r} must contain at least two groups")
    return np.column_stack([reduced, tested]), reduced.shape[1]


def _ols_geometry(design: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(design) <= design.shape[1]:
        raise ValueError("design must have positive residual degrees of freedom")
    if not np.isfinite(design).all():
        raise ValueError("design must contain only finite values")
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("design matrix is rank deficient")
    basis, triangular = np.linalg.qr(design, mode="reduced")
    leverage = np.square(basis).sum(axis=1)
    if np.any(1.0 - leverage < 1e-8):
        raise ValueError("unit leverage prevents residual-based inference")
    return basis, np.linalg.solve(triangular, basis.T), leverage


def wild_bootstrap_location_test(
    coordinates: pd.DataFrame | np.ndarray,
    metadata: pd.DataFrame,
    *,
    term: str,
    covariates: Sequence[str],
    n_bootstrap: int = 999,
    random_state: int = 42,
) -> dict[str, float | int]:
    """Test an adjusted mean shift using a heteroscedastic wild bootstrap.

    Parameters
    ----------
    coordinates
        Participant-by-coordinate Euclidean data, such as a complete ILR
        representation. DataFrame rows align metadata by participant ID.
    metadata
        Independent participants with a categorical tested term and additive
        nuisance covariates. Cohort is a fixed covariate, not a resampling unit.
    term, covariates
        Mean-model columns. Numeric covariates enter linearly.
    n_bootstrap, random_state
        Rademacher draws and reproducible seed. One sign is shared across all
        coordinates of a participant, preserving within-profile dependence.

    Notes
    -----
    The statistic is the squared norm of the response projected onto the
    tested term after nuisance adjustment. Bootstrap samples impose the null
    mean and use HC2-scaled full-model residuals, retaining unequal covariance.
    Orthogonality lets us project those residuals directly without materializing
    the null fitted mean. No response covariance inversion is required.
    Validity is asymptotic and requires a correctly specified conditional mean
    and independent participants; it does not establish cohort generalization.

    Raises
    ------
    ValueError
        If resampling, coordinates, identities, or the design are invalid.
    KeyError
        If required metadata columns are missing.
    """
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1")
    response, aligned = _aligned_inputs(coordinates, metadata)
    if not aligned.index.is_unique or response.shape[1] == 0:
        raise ValueError("unique participant IDs and at least one coordinate required")
    design, n_nuisance = _sensitivity_design(aligned, term, covariates)
    basis, _, leverage = _ols_geometry(design)
    term_basis = basis[:, n_nuisance:]
    statistic = float(np.square(term_basis.T @ response).sum())
    residuals = response - basis @ (basis.T @ response)
    residuals /= np.sqrt(1.0 - leverage)[:, None]
    rng = np.random.default_rng(random_state)
    exceedances = 0
    for _ in range(n_bootstrap):
        signs = rng.choice((-1.0, 1.0), size=(len(response), 1))
        simulated = float(np.square(term_basis.T @ (signs * residuals)).sum())
        exceedances += simulated >= statistic - 1e-12
    return {
        "statistic": statistic,
        "p_value": (exceedances + 1) / (n_bootstrap + 1),
        "df_term": design.shape[1] - n_nuisance,
        "n_bootstrap": n_bootstrap,
        "p_resolution": 1 / (n_bootstrap + 1),
    }


def _fit_residual_spread(
    response: np.ndarray,
    mean_design: np.ndarray,
    spread_design: np.ndarray,
    n_nuisance: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean_basis, _, mean_leverage = _ols_geometry(mean_design)
    residuals = response - mean_basis @ (mean_basis.T @ response)
    spread = np.square(residuals).sum(axis=1) / (1.0 - mean_leverage)
    _, inverse, leverage = _ols_geometry(spread_design)
    coefficients = inverse @ spread
    scaled = (spread - spread_design @ coefficients) / (1.0 - leverage)
    influence = inverse[n_nuisance:] * scaled[None, :]
    covariance = influence @ influence.T
    if np.linalg.matrix_rank(covariance) != len(covariance):
        raise ValueError("residual-spread covariance is singular")
    return coefficients[n_nuisance:], covariance, spread


def adjusted_dispersion_test(
    coordinates: pd.DataFrame | np.ndarray,
    metadata: pd.DataFrame,
    *,
    group: str,
    covariates: Sequence[str],
    cohort: str,
    n_bootstrap: int = 999,
    random_state: int = 42,
) -> AdjustedDispersionResult:
    """Compare conditional squared residual distances with a refitted bootstrap.

    Parameters
    ----------
    coordinates
        Euclidean participant profiles; full ILR coordinates give squared
        Aitchison distances. DataFrame rows align metadata by participant ID.
    metadata
        Independent participants; all observed group-by-cohort cells need at
        least three participants. Unobserved cells are not extrapolated.
    group, covariates, cohort
        Categorical diagnosis/outcome, additive nuisance columns, and cohort.
        The mean model has group-by-cohort cell intercepts and the remaining
        covariates. The spread model regresses HC2-scaled squared residual
        norms on additive covariates, cohort, and group. Numeric effects are
        linear. The estimand is a group difference in conditional total
        residual variance, not equality of covariance matrices or PERMDISP.
    n_bootstrap, random_state
        Participant pairs draws within group-by-cohort cells, preserving cell
        counts and refitting BOTH models. The HC3 Wald bootstrap is centered
        on the observed group coefficients to approximate the null.

    Notes
    -----
    Inference assumes the declared mean and spread models and independent
    participants within recruitment strata. HC2 is a leverage adjustment, not
    an exact unbiasedness claim under arbitrary heteroscedasticity. Incomplete
    bootstraps return a missing p-value with their valid-replicate count.
    Group RMS summaries are descriptive, not covariate-standardized effects.

    Raises
    ------
    ValueError
        If resampling, identities, cells, or fitted designs are not estimable.
    KeyError
        If required metadata columns are missing.
    """
    if n_bootstrap < 1 or cohort == group:
        raise ValueError("positive n_bootstrap and distinct cohort/group required")
    response, aligned = _aligned_inputs(coordinates, metadata)
    if not aligned.index.is_unique or response.shape[1] == 0:
        raise ValueError("unique participant IDs and at least one coordinate required")
    if aligned[[group, cohort]].isna().any().any():
        raise ValueError("group and cohort cannot contain missing values")
    nuisance = list(dict.fromkeys([*covariates, cohort]))
    spread_design, n_nuisance = _sensitivity_design(aligned, group, nuisance)
    cells = aligned.groupby([cohort, group], observed=True, sort=True).indices
    if any(len(indices) < 3 for indices in cells.values()):
        raise ValueError(
            "each observed group-by-cohort cell needs at least 3 participants"
        )
    cell_codes = pd.factorize(pd.MultiIndex.from_frame(aligned[[cohort, group]]))[0]
    cell_indicators = np.eye(len(cells))[cell_codes]
    mean_design = np.column_stack(
        [
            cell_indicators,
            _encode_columns(aligned, [c for c in nuisance if c != cohort]),
        ]
    )
    theta, covariance, spread = _fit_residual_spread(
        response, mean_design, spread_design, n_nuisance
    )
    statistic = float(theta @ np.linalg.solve(covariance, theta))
    rng = np.random.default_rng(random_state)
    exceedances = 0
    valid = 0
    for _ in range(n_bootstrap):
        indices = np.concatenate(
            [rng.choice(cell, size=len(cell), replace=True) for cell in cells.values()]
        )
        try:
            boot_theta, boot_covariance, _ = _fit_residual_spread(
                response[indices],
                mean_design[indices],
                spread_design[indices],
                n_nuisance,
            )
        except ValueError:
            continue
        centered = boot_theta - theta
        simulated = float(centered @ np.linalg.solve(boot_covariance, centered))
        exceedances += simulated >= statistic - 1e-12
        valid += 1
    records = [
        {
            "Cohort": site,
            "Group": label,
            "n": len(indices),
            "Mean squared residual distance": float(spread[indices].mean()),
            "RMS residual distance": float(np.sqrt(spread[indices].mean())),
        }
        for (site, label), indices in cells.items()
    ]
    levels = aligned[group].astype("category").cat.categories
    effects = {
        label: float(value) for label, value in zip(levels[1:], theta, strict=True)
    }
    errors = {
        label: float(value)
        for label, value in zip(levels[1:], np.sqrt(np.diag(covariance)), strict=True)
    }
    for record in records:
        record["Reference group"] = str(levels[0])
        record["Adjusted spread difference"] = effects.get(record["Group"], 0.0)
        record["HC3 standard error"] = errors.get(record["Group"], np.nan)
    inference = pd.Series(
        {
            "statistic": statistic,
            "df_term": len(theta),
            "p_value": (exceedances + 1) / (n_bootstrap + 1)
            if valid == n_bootstrap
            else np.nan,
            "n_bootstrap": n_bootstrap,
            "valid_bootstrap": valid,
            "valid_fraction": valid / n_bootstrap,
            "p_resolution": 1 / (n_bootstrap + 1),
            "status": "OK" if valid == n_bootstrap else "INCOMPLETE_BOOTSTRAP",
        }
    )
    return AdjustedDispersionResult(inference, pd.DataFrame(records))


def run_global_composition_sensitivity(
    representations: SimilarityRepresentations,
    feature_cols: Sequence[str],
    *,
    diagnostic_comparison: str,
    term: str,
    covariates: Sequence[str],
    cohort: str,
    n_bootstrap: int = 999,
    random_state: int = 42,
) -> AdjustedDispersionResult:
    """Compare reference, robust location, and conditional spread on full ILRs.

    Parameters
    ----------
    representations, feature_cols
        Validated deterministic CLR profiles and their complete ordered peak
        identities. Helmert ILRs preserve the full Aitchison geometry.
    diagnostic_comparison, term, covariates, cohort
        Explicit comparison label, categorical group, additive nuisance columns,
        and recruitment cohort. These are recorded in the returned summary.
    n_bootstrap, random_state
        Draw count and seed, also used for the reference permutation analysis.

    Returns
    -------
    AdjustedDispersionResult
        Contrast-level inference and descriptive cohort-by-group residual RMS.
        Multiplicity adjustment belongs to the declared family of contrasts.

    Raises
    ------
    ValueError
        If the CLR feature set, identities, or model designs are invalid.
    KeyError
        If declared peak or metadata columns are missing.
    """
    features = list(feature_cols)
    frame = representations.clr
    if cohort not in covariates:
        raise ValueError("cohort must be included among location covariates")
    if len(features) < 2 or len(set(features)) != len(features):
        raise ValueError("at least two unique CLR peak identities required")
    values = frame[features].to_numpy(dtype=float)
    if not np.allclose(values.sum(axis=1), 0.0, rtol=0, atol=1e-10):
        raise ValueError("complete CLR profiles must sum to zero")
    ilr = pd.DataFrame(values @ helmert(len(features)).T, index=frame.index)
    reference = run_global_similarity_inference(
        representations,
        features,
        diagnostic_comparison=diagnostic_comparison,
        term=term,
        covariates=covariates,
        blocks=cohort,
        n_permutations=n_bootstrap,
        random_state=random_state,
    )
    location = wild_bootstrap_location_test(
        ilr,
        frame,
        term=term,
        covariates=covariates,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    dispersion = adjusted_dispersion_test(
        ilr,
        frame,
        group=term,
        covariates=covariates,
        cohort=cohort,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    summary = reference.to_dict()
    summary.update(
        {
            "n": len(frame),
            "Cohorts": ", ".join(sorted(frame[cohort].astype(str).unique())),
            "Group counts": "; ".join(
                f"{label}={count}"
                for label, count in frame[term].value_counts(sort=False).items()
            ),
            "Covariates": ", ".join(covariates),
            "Coordinate system": f"Full Helmert ILR ({len(features) - 1} coordinates)",
            "Peak identities": ", ".join(features),
            "Mean model": "Cohort x group cell intercepts; additive remaining covariates",
            "Spread model": "HC2 squared residual norm; additive covariates and group",
            "Location statistic": location["statistic"],
            "Location df term": location["df_term"],
            "Location p": location["p_value"],
            "Location resampling": "Null mean; HC2 full residuals; participant Rademacher",
            "Dispersion estimand": "Group coefficients in conditional squared residual norm",
            "Dispersion statistic": dispersion.inference["statistic"],
            "Dispersion df term": dispersion.inference["df_term"],
            "Dispersion p": dispersion.inference["p_value"],
            "Dispersion resampling": "Centered pairs bootstrap within cohort x group; refit both models",
            "Dispersion valid bootstrap": dispersion.inference["valid_bootstrap"],
            "Dispersion valid fraction": dispersion.inference["valid_fraction"],
            "Status": dispersion.inference["status"],
            "Bootstrap draws": n_bootstrap,
            "Random seed": random_state,
            "Analysis role": "Post-hoc sensitivity; supporting biological context",
        }
    )
    return AdjustedDispersionResult(pd.Series(summary), dispersion.groups)
