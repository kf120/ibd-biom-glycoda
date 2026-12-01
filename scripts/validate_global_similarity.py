"""Check global location/spread inference under known simulated alternatives."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ibd_biom_glycoda.analysis.similarity import (
    adjusted_dispersion_test,
    wild_bootstrap_location_test,
)


def simulate_profiles(
    rng: np.random.Generator, *, groups: int, mean_shift: bool, spread_shift: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate six-dimensional log-ratio profiles with unequal recruitment.

    Group counts vary by cohort, including one absent control cell, as in the
    study. Age/sex distributions differ by group and cohort. Group-specific
    mean offsets are included only in mean-shift scenarios; the covariance
    shape also differs by group when spread changes.
    """
    counts = np.array(
        [[35, 25, 40, 45], [15, 65, 50, 25], [55, 0, 25, 20], [25, 25, 15, 12]]
    )
    if groups == 2:
        counts = np.column_stack([counts[:, :2].sum(axis=1), counts[:, 2:].sum(axis=1)])
    cells = [(site, group) for site in range(4) for group in range(groups)]
    labels = np.concatenate([np.tile(cell, (counts[cell], 1)) for cell in cells])
    site, group = labels.T
    age = rng.normal(size=len(labels)) + 0.4 * group + 0.3 * site
    sex = rng.binomial(1, 0.35 + 0.1 * (group % 2), size=len(labels))
    metadata = pd.DataFrame(
        {"group": group.astype(str), "cohort": site.astype(str), "age": age, "sex": sex}
    )
    residuals = rng.normal(size=(len(labels), 6))
    residuals[:, 1] += 0.5 * residuals[:, 0]
    if spread_shift:
        residuals *= np.where(group == groups - 1, 2.0, 1.0)[:, None]
        residuals[:, 0] *= np.where(group == groups - 1, 1.5, 1.0)
    mean = (2 * age + 0.8 * sex + site)[:, None] * np.linspace(-1, 1, 6)
    if mean_shift:
        mean += (group == groups - 1)[:, None] * np.array([1.0, -0.5, 0.5, 0, 0, 0])
    return pd.DataFrame(mean + residuals), metadata


def validate(n_simulations: int, n_bootstrap: int, seed: int) -> pd.DataFrame:
    """Estimate rejection rates; Monte Carlo intervals quantify their precision."""
    rng = np.random.default_rng(seed)
    records = []
    for groups in (2, 4):
        for mean_shift, spread_shift in ((False, False), (False, True), (True, False)):
            rejected = {"location": 0, "dispersion": 0}
            valid = {"location": 0, "dispersion": 0}
            for _ in range(n_simulations):
                response, metadata = simulate_profiles(
                    rng, groups=groups, mean_shift=mean_shift, spread_shift=spread_shift
                )
                draw_seed = int(rng.integers(2**31))
                location = wild_bootstrap_location_test(
                    response,
                    metadata,
                    term="group",
                    covariates=["age", "sex", "cohort"],
                    n_bootstrap=n_bootstrap,
                    random_state=draw_seed,
                )
                dispersion = adjusted_dispersion_test(
                    response,
                    metadata,
                    group="group",
                    covariates=["age", "sex", "cohort"],
                    cohort="cohort",
                    n_bootstrap=n_bootstrap,
                    random_state=draw_seed,
                )
                for method, p_value in (
                    ("location", location["p_value"]),
                    ("dispersion", dispersion.inference["p_value"]),
                ):
                    if np.isfinite(p_value):
                        valid[method] += 1
                        rejected[method] += p_value <= 0.05
            for method in rejected:
                interval = binomtest(rejected[method], valid[method]).proportion_ci()
                records.append(
                    {
                        "Groups": groups,
                        "Mean shift": mean_shift,
                        "Spread shift": spread_shift,
                        "Method": method,
                        "Simulations": n_simulations,
                        "Valid": valid[method],
                        "Rejected": rejected[method],
                        "Rejection rate": rejected[method] / valid[method],
                        "Monte Carlo lower": interval.low,
                        "Monte Carlo upper": interval.high,
                        "Bootstrap draws": n_bootstrap,
                        "Seed": seed,
                    }
                )
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=int, default=120)
    parser.add_argument("--bootstrap", type=int, default=199)
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "similarity"
    )
    args = parser.parse_args()
    if args.simulations < 1 or args.bootstrap < 19:
        parser.error("use at least one simulation and 19 bootstrap draws")
    with threadpool_limits(limits=1):
        results = validate(args.simulations, args.bootstrap, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "global_similarity_simulations.csv", index=False)
    lines = [
        "# Global similarity validation",
        "",
        "Synthetic-data evidence, not participant-level study results.",
        "",
        f"Fixed seed: {args.seed}; {args.simulations} datasets per scenario; {args.bootstrap} bootstrap draws.",
        "Independent participants; unequal group/cohort sizes; linear age/sex mean effects; cohort shifts; six coordinates.",
        "Mean shifts and covariance shifts are varied separately. Dispersion nulls include the mean-shift scenario.",
        "Intervals below quantify Monte Carlo uncertainty in rejection rates, not clinical effect uncertainty.",
        "",
        "| Groups | Mean shift | Spread shift | Test | Valid | Rejection rate (95% MC CI) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for record in results.to_dict("records"):
        lines.append(
            f"| {record['Groups']} | {record['Mean shift']} | {record['Spread shift']} | {record['Method']} | "
            f"{record['Valid']} | {record['Rejection rate']:.3f} ({record['Monte Carlo lower']:.3f}, {record['Monte Carlo upper']:.3f}) |"
        )
    lines += [
        "",
        "Location uses the projected sum of squares with a null mean and HC2 full-model residual multipliers.",
        "Dispersion uses HC2 squared residual norms, an HC3 auxiliary Wald statistic, and centered stratified pairs resampling with both models refitted.",
        "These are asymptotic sensitivity procedures. This finite simulation does not establish validity under arbitrary nonlinear mean/spread models, dependent participants, extreme leverage, or all covariance structures.",
        "Small-cell inference remains especially uncertain. Reference regression comparisons and coordinate/identity invariants are tested in tests/analysis/test_similarity_sensitivity.py.",
    ]
    (args.output_dir / "global_similarity_validation.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
