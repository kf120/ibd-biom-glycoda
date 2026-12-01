"""
@author: Konstantinos Flevaris
"""

import random

import glycowork.glycan_data.stats as glwstats
import numpy as np


def seed_everything(seed):
    """
    Set random seed for reproducibility.

    Parameters:
    seed (int): Seed value for random number generators.
    """
    random.seed(seed)
    np.random.seed(seed)

    # ensure glwstats uses the same RNG
    glwstats.rng = np.random.default_rng(seed)


def drop_low_abundant_GPs(df, threshold=2.0, min_samples=0.5):
    """
    Drops columns containing the specified substring if most values are below the threshold,
    then renormalizes the remaining columns to sum to 100%.

    Parameters:
    df (pd.DataFrame): Input DataFrame
    substring (str): Substring to identify columns for processing (default: 'GP')
    threshold (float): Threshold percentage for dropping columns (default: 2.0)
    min_samples (float): Minimum proportion of samples that should be above threshold (default: 0.5)

    Returns:
    pd.DataFrame: Processed DataFrame with low abundant GPs dropped and remaining GPs renormalized
    """
    coda_patterns = ["GP", "A1", "A2", "M5"]
    gp_columns = [
        col for col in df.columns if any(pattern in col for pattern in coda_patterns)
    ]

    df_processed = df.copy()

    above_threshold = (df_processed[gp_columns] > threshold).mean()
    columns_to_keep = above_threshold[above_threshold > min_samples].index.tolist()

    columns_to_drop = [col for col in gp_columns if col not in columns_to_keep]
    df_processed.drop(columns=columns_to_drop, inplace=True)

    gp_columns_kept = [col for col in columns_to_keep if col in df_processed.columns]
    row_sums = df_processed[gp_columns_kept].sum(axis=1)
    df_processed[gp_columns_kept] = (
        df_processed[gp_columns_kept].div(row_sums, axis=0) * 100
    )

    print(f"Dropped {len(columns_to_drop)} low abundant GP columns: {columns_to_drop}")
    print(f"Retained {len(gp_columns_kept)} GP columns: {gp_columns_kept}")

    return df_processed, gp_columns_kept


def get_safe_index(data, indices):
    """Index data safely, handling both DataFrames and arrays."""
    return data.iloc[indices] if hasattr(data, "iloc") else data[indices]


def add_pvalue_with_significance(comparison_df, row_name, pvalue, alpha=0.05):
    """
    Add formatted p-value with significance marker to DataFrame in-place.

    Parameters
    ----------
    comparison_df : pd.DataFrame
        DataFrame to update.
    row_name : str
        Row label to update.
    pvalue : float
        P-value to format.
    alpha : float
        Significance threshold.
    """
    significance_indicator = " (*)" if pvalue < alpha else ""
    if pvalue < 1e-3:
        comparison_df.loc[row_name, "p-value"] = f"p < 0.001{significance_indicator}"
    else:
        comparison_df.loc[row_name, "p-value"] = f"{pvalue:.2f}{significance_indicator}"


def get_median_iqr(x):
    """
    Return median and IQR as formatted string.

    Parameters
    ----------
    x : pd.Series
        Input series.
    """
    median = x.median()
    q1, q3 = x.quantile([0.25, 0.75])
    return f"{median:.1f} ({q1:.1f}-{q3:.1f})"


def get_count_percentage(x):
    """
    Return count and percentage as formatted string.

    Parameters
    ----------
    x : pd.Series
        Input series.
    """
    count = x.sum()
    percentage = (count / len(x)) * 100
    return f"{count} ({percentage:.1f}%)"
