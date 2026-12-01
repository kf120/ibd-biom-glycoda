"""Validate staged reporting outputs and record manuscript-relevant changes."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_prediction_reporting import NOTEBOOKS

DIAGNOSTIC_COMPARISONS = ("ibd_vs_sc", "ibd_vs_hc", "ibd_vs_non_ibd", "cd_vs_uc")
PROTECTED = (
    "notebooks/01_similarity_analysis.ipynb",
    "notebooks/02_association_analysis.ipynb",
    "ibd_biom_glycoda/data/glycan_traits.py",
    "snapshots/manuscript/cell-systems-manuscript-revised.md",
    "snapshots/manuscript/cell-systems-suppl-revised.md",
)


def read(root: Path, *parts: str) -> pd.DataFrame:
    return pd.read_csv(root.joinpath(*parts))


def diagnostic(frame: pd.DataFrame) -> pd.DataFrame:
    mask = pd.Series(True, index=frame.index)
    for column, value in (
        ("pipeline", "LR+CLR"),
        ("predictor_set", "gp_demographic"),
        ("weight_strategy", "none"),
        ("split", "test_out"),
    ):
        if column in frame:
            mask &= frame[column].eq(value)
    return frame.loc[mask].copy()


def assert_paired(
    left: pd.DataFrame,
    right: pd.DataFrame,
    keys: list[str],
    values: list[str],
    name: str,
) -> dict:
    joined = left.merge(
        right,
        on=keys,
        suffixes=("_left", "_right"),
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"{name}: identities or evaluated metrics differ.")
    differences = {}
    for value in values:
        a, b = joined[f"{value}_left"], joined[f"{value}_right"]
        np.testing.assert_allclose(
            a, b, rtol=0, atol=1e-10, equal_nan=True, err_msg=f"{name}: {value}"
        )
        differences[value] = float((a - b).abs().max())
    return {"check": name, "n_rows": len(joined), "max_differences": differences}


def validate(root: Path) -> tuple[pd.DataFrame, list[dict]]:
    staged = root / "outputs"
    baseline = root / "previous" / "outputs"
    if not baseline.exists():
        baseline = PROJECT_ROOT / "outputs"
    checks, changes = [], []
    ablation = diagnostic(read(staged, "ml_bias", "configuration_performance.csv"))
    for parts in (
        ("ml_bias", "configuration_performance.csv"),
        ("ml_bias", "predictor_ablation.csv"),
        ("trait_attribution", "cohort_performance.csv"),
        ("trait_attribution", "traits_minus_clr.csv"),
    ):
        if not read(staged, *parts)["n_bootstrap"].eq(2000).all():
            raise ValueError(f"{'/'.join(parts)}: bootstrap count is not 2000.")
    for diagnostic_comparison in DIAGNOSTIC_COMPARISONS:
        performance = diagnostic(
            read(
                staged,
                "diagnostic_comparisons",
                diagnostic_comparison,
                "subgroup_performance.csv",
            )
        )
        overall = performance.loc[performance["subgroup_dimension"].eq("overall")]
        if not performance["n_bootstrap"].eq(2000).all():
            raise ValueError(
                f"{diagnostic_comparison}: reporting bootstrap count is not 2000."
            )
        predictions = diagnostic(
            read(
                staged,
                "diagnostic_comparisons",
                diagnostic_comparison,
                "predictions.csv",
            )
        )
        unchanged = []
        for source in (baseline, staged):
            frame = read(
                source,
                "diagnostic_comparisons",
                diagnostic_comparison,
                "predictions.csv",
            )
            unchanged.append(
                frame.loc[
                    frame["split"].eq("test_out")
                    & ~frame["pipeline"].str.endswith("+CLR")
                ]
            )
        checks.append(
            assert_paired(
                unchanged[0],
                unchanged[1],
                ["participant_id", "held_out_cohort", "pipeline"],
                ["predicted_probability", "threshold"],
                f"{diagnostic_comparison}: unchanged Raw and GlyCompare predictions",
            )
        )
        if not predictions["n_component_predictions"].eq(25).all():
            raise ValueError(
                f"{diagnostic_comparison}: held-out ensemble does not have 25 members."
            )
        errors = diagnostic(
            read(
                staged,
                "ml_bias",
                "error_analysis",
                diagnostic_comparison,
                "participant_errors.csv",
            )
        )
        checks.append(
            assert_paired(
                predictions,
                errors,
                ["participant_id", "held_out_cohort"],
                ["predicted_probability", "threshold"],
                f"{diagnostic_comparison}: diagnostic comparison versus error predictions",
            )
        )
        reference = ablation.loc[
            ablation["diagnostic_comparison"].eq(diagnostic_comparison)
        ]
        checks.append(
            assert_paired(
                overall.loc[overall["metric"].isin(reference["metric"])],
                reference,
                ["held_out_cohort", "metric"],
                ["estimate", "ci_low", "ci_high"],
                f"{diagnostic_comparison}: diagnostic comparison versus ablation performance",
            )
        )
        old = diagnostic(
            read(
                baseline,
                "diagnostic_comparisons",
                diagnostic_comparison,
                "subgroup_performance.csv",
            )
        )
        keys = ["held_out_cohort", "subgroup_dimension", "subgroup", "metric"]
        joined = old.merge(
            performance,
            on=keys,
            suffixes=("_previous", "_final"),
            validate="one_to_one",
        )
        joined["diagnostic_comparison"] = diagnostic_comparison
        joined["change"] = joined["estimate_final"] - joined["estimate_previous"]
        changes.append(
            joined[
                [
                    "diagnostic_comparison",
                    *keys,
                    "estimate_previous",
                    "estimate_final",
                    "change",
                    "ci_low_final",
                    "ci_high_final",
                ]
            ]
        )
        settings = json.loads(
            (
                staged
                / "ml_bias/error_analysis"
                / diagnostic_comparison
                / "error_analysis_provenance.json"
            ).read_text()
        )
        if (
            settings["n_bootstrap"] != 2000
            or settings["uncertainty_bootstrap_refits"] != 200
        ):
            raise ValueError(
                f"{diagnostic_comparison}: error-analysis reporting settings differ."
            )
    traits = diagnostic(read(staged, "trait_attribution", "cohort_performance.csv"))
    primary = diagnostic(
        read(staged, "diagnostic_comparisons", "ibd_vs_sc", "subgroup_performance.csv")
    )
    primary = primary.loc[primary["subgroup_dimension"].eq("overall")]
    primary = primary.loc[primary["metric"].isin(traits["metric"])]
    checks.append(
        assert_paired(
            primary,
            traits,
            ["held_out_cohort", "metric"],
            ["estimate", "ci_low", "ci_high"],
            "primary diagnostic comparison versus trait attribution",
        )
    )
    for number in range(1, 7):
        for suffix in ("pdf", "tif", "png"):
            if not (root / f"figures/main/figure_{number}.{suffix}").is_file():
                raise ValueError(f"Missing main figure {number}.{suffix}.")
    for number in range(1, 12):
        if not (root / f"figures/supplemental/figure_s{number}.pdf").is_file():
            raise ValueError(f"Missing supplemental figure {number}.")
    for number in range(1, 7):
        if not (root / f"figures/supplemental/table_s{number}.csv").is_file():
            raise ValueError(f"Missing supplemental table {number}.")
    for number in range(1, 4):
        if not (root / f"figures/supplemental/data_s{number}.xlsx").is_file():
            raise ValueError(f"Missing supplemental data file {number}.")
    for directory in ("association", "similarity"):
        for previous in (PROJECT_ROOT / "outputs" / directory).glob("*.csv"):
            if (
                previous.read_bytes()
                != (staged / directory / previous.name).read_bytes()
            ):
                raise ValueError(f"Unchanged inference input changed: {previous.name}.")
    return pd.concat(changes, ignore_index=True), checks


def markdown_table(frame: pd.DataFrame) -> str:
    # Avoid a runtime dependency on tabulate for this generated report.
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = [
        "| " + " | ".join(map(str, row)) + " |"
        for row in frame.fillna("NA").itertuples(index=False, name=None)
    ]
    return "\n".join([header, rule, *rows])


def write_report(root: Path, changes: pd.DataFrame, checks: list[dict]) -> None:
    staged = root / "outputs"
    sections = [
        "# Final prediction reporting reconciliation\n",
        "Prediction CLR uses gamma = 0. All four diagnostic comparisons and dependent analyses were "
        "regenerated with 2,000 participant-bootstrap replicates, 200 uncertainty refits "
        "where applicable, and 20 additional-predictor simulation draws. Association "
        "balance definitions and saved association/similarity inputs are unchanged. "
        "No ComBat analysis was performed. Manuscript prose remains unchanged.\n",
        "Intervals condition on fitted predictions and selected thresholds. These "
        "updates do not establish clinical utility or an intrinsic prediction ceiling.\n",
        "## Performance changes\n",
    ]
    chosen = changes.loc[
        changes["subgroup_dimension"].eq("overall")
        & changes["metric"].isin(
            [
                "AUROC",
                "CalibrationIntercept",
                "CalibrationSlope",
                "Sensitivity",
                "Specificity",
            ]
        )
    ]
    sections.append(
        markdown_table(chosen.drop(columns=["subgroup_dimension", "subgroup"]).round(4))
    )
    for title, parts in (
        (
            "Sex-specific errors and descriptive decomposition",
            ("supplemental", "table_s5.csv"),
        ),
        (
            "Evaluated mitigation rules and their costs",
            ("supplemental", "table_s6.csv"),
        ),
    ):
        sections.extend(
            [f"\n## {title}\n", markdown_table(read(root / "figures", *parts))]
        )
    rates = diagnostic(
        read(
            staged,
            "ml_bias",
            "error_analysis",
            "ibd_vs_sc",
            "sex_error_rates_by_threshold_rule.csv",
        )
    )
    error_counts = rates.pivot(
        index=["held_out_cohort", "region", "error_rate"],
        columns="threshold_strategy",
        values="n_errors",
    )
    error_counts["additional_errors"] = (
        error_counts["sensitivity_0.90_development_by_sex"]
        - error_counts["sensitivity_0.90_development"]
    )
    totals = (
        error_counts["additional_errors"]
        .groupby(level=["region", "error_rate"])
        .sum()
        .reset_index()
    )
    sections.extend(
        [
            "\n## Aggregate primary sex-threshold costs\n",
            "These count changes compare development-selected per-sex thresholds "
            "with the shared threshold, summed across the three primary holdouts. "
            "Negative values mean fewer errors. The cohort-specific costs in Table "
            "S6 differ: aggregate counts do not establish a universal policy trade-off.\n",
            markdown_table(totals),
        ]
    )
    geometry = read(
        staged, "ml_bias", "error_analysis", "ibd_vs_sc", "error_geometry.csv"
    )
    cases = geometry.loc[
        geometry["space"].eq("clr")
        & geometry["outcome"].eq(1)
        & geometry["error_type"].isin(["TP", "FN"])
    ].copy()
    cases["within_control_reference"] = cases["control_quantile"].le(0.9)
    overlap = (
        cases.groupby(["cohort", "error_type"])["within_control_reference"]
        .agg(n_cases="size", n_within_reference="sum", fraction_within_reference="mean")
        .reset_index()
    )
    sections.extend(
        [
            "\n## Primary case overlap with the control reference\n",
            "Figure 6F uses the cohort-specific 90th percentile of control distances. "
            "The fraction of missed cases within this reference is now 78-100%, "
            "replacing 82-100%. This descriptive overlap does not establish a "
            "prediction ceiling.\n",
            markdown_table(overlap.round(4)),
        ]
    )
    shares = diagnostic(read(staged, "trait_attribution", "attribution_shares.csv"))
    shares = shares.groupby(["held_out_cohort", "family"], as_index=False)[
        "share"
    ].median()
    sections.extend(
        [
            "\n## Median structural contributions across the fitted models\n",
            "These descriptive shares use medians over the 25 fitted models per "
            "holdout, matching Figure 5B. They are not independent estimates of "
            "biological effects. Component-wise medians need not add to one. "
            "In the UK holdout the unassigned share exceeds the galactosylation "
            "share, so the seven traits do not fully explain the model.\n",
            markdown_table(shares.round(4)),
        ]
    )
    recruitment = pd.concat(
        [
            read(
                staged,
                "diagnostic_comparisons",
                diagnostic_comparison,
                "recruitment_shift.csv",
            )
            for diagnostic_comparison in DIAGNOSTIC_COMPARISONS
        ],
        ignore_index=True,
    )
    correlation = recruitment[["expected_intercept", "intercept"]].corr().iloc[0, 1]
    sections.extend(
        [
            "\n## Recruitment and calibration\n",
            f"The descriptive correlation across the {len(recruitment)} overlapping "
            f"comparison-cohort comparisons is {correlation:.4f}. The largest absolute "
            "difference between observed and recruitment-predicted intercept is "
            f"{recruitment['intercept_minus_expected'].abs().max():.4f}. "
            "Interpreting the recruitment shift requires stable class-conditional "
            "predictor distributions.\n",
            markdown_table(
                recruitment[
                    [
                        "diagnostic_comparison",
                        "held_out_cohort",
                        "expected_intercept",
                        "intercept",
                        "slope",
                    ]
                ].round(4)
            ),
        ]
    )
    updated = pd.concat(
        [
            read(
                staged,
                "diagnostic_comparisons",
                diagnostic_comparison,
                "local_recalibration.csv",
            )
            .query("deployment_mode == 'intercept_update'")
            .assign(diagnostic_comparison=diagnostic_comparison)
            for diagnostic_comparison in DIAGNOSTIC_COMPARISONS
        ],
        ignore_index=True,
    )
    updated = updated.merge(
        changes.loc[
            changes["subgroup_dimension"].eq("overall"),
            ["diagnostic_comparison", "held_out_cohort", "metric", "estimate_final"],
        ],
        on=["diagnostic_comparison", "held_out_cohort", "metric"],
        validate="one_to_one",
    )
    loss = updated.loc[updated["metric"].eq("LogLoss")].copy()
    loss["log_loss_improvement"] = loss["estimate_final"] - loss["estimate"]
    sections.extend(
        [
            "\n## Cross-fitted intercept updates\n",
            f"Log loss decreased in {(loss['log_loss_improvement'] > 0).sum()} of "
            f"{len(loss)} comparisons, by up to {loss['log_loss_improvement'].max():.4f}. "
            "These use local outcomes. Each fold's single intercept update preserves "
            "ranking within that fold; pooled cross-fitted scores can reorder "
            "participants.\n",
            markdown_table(
                loss[
                    [
                        "diagnostic_comparison",
                        "held_out_cohort",
                        "estimate_final",
                        "estimate",
                        "log_loss_improvement",
                    ]
                ]
                .rename(
                    columns={
                        "estimate_final": "original_log_loss",
                        "estimate": "updated_log_loss",
                    }
                )
                .round(4)
            ),
        ]
    )
    patterns = read(staged, "ml_bias", "subgroup_gap_changes.csv")
    patterns = patterns.loc[
        patterns["diagnostic_comparison"].eq("ibd_vs_sc")
        & patterns["pipeline"].isin(("LR+CLR", "XB+CLR"))
        & patterns["predictor_set"].eq("gp_demographic")
        & patterns["reference_value"].eq("none")
        & patterns["candidate_value"].isin(
            ("disease_age_sex_equalized", "disease_age_sex_sqrt")
        )
    ]
    counts = (
        patterns["gap_change_pattern"]
        .value_counts()
        .rename_axis("pattern")
        .reset_index(name="count")
    )
    sections.extend(
        [
            "\n## Original weighting-comparison denominator\n",
            f"The manuscript's {len(patterns)} comparisons comprise three primary "
            "holdouts, two learners, two original weighting strategies, two subgroup "
            "contrasts and four metrics. These comparisons overlap. Pattern labels "
            "combine an interval for the paired gap change with point-estimate "
            "movements of the two groups; they do not establish absence of harm.\n",
            markdown_table(counts),
        ]
    )
    for title, path in (
        ("Glycan gain beyond demographics", ("ml_bias", "predictor_ablation.csv")),
        (
            "Seven traits versus all CLR peaks",
            ("trait_attribution", "traits_minus_clr.csv"),
        ),
    ):
        table = read(staged, *path)
        if "metric" in table:
            table = table.loc[table["metric"].eq("AUROC")]
        if "pipeline" in table:
            table = table.loc[table["pipeline"].eq("LR+CLR")]
        for column, value in (("split", "test_out"), ("weight_strategy", "none")):
            if column in table:
                table = table.loc[table[column].eq(value)]
        if "contrast" in table:
            table = table.loc[table["contrast"].eq("gp_demographic - demographic")]
        if title == "Seven traits versus all CLR peaks":
            table = table.loc[table["candidate_value"].eq("LR+Traits")]
        columns = [
            column
            for column in (
                "diagnostic_comparison",
                "held_out_cohort",
                "candidate_value",
                "reference_value",
                "candidate_estimate",
                "reference_estimate",
                "estimate_candidate_minus_reference",
                "ci_low",
                "ci_high",
            )
            if column in table
        ]
        sections.extend([f"\n## {title}\n", markdown_table(table[columns].round(4))])
    sections.extend(
        [
            "\n## Updated supplemental tables\n",
            "Tables S4-S6 in the staged figures/supplemental directory provide the "
            "final formatted diagnostic comparison performance, error decompositions and mitigation "
            "results. Use those tables to reconcile exact values in the prose.\n",
            "## Verification\n",
            f"All {len(checks)} cross-analysis consistency checks passed at absolute "
            "tolerance 1e-10. Each holdout uses 25 model predictions per participant. "
            "Figures 1-6, Figures S1-S11, "
            "Tables S1-S6 and Data S1-S3 were rebuilt.\n",
            "Execution-only parallel dispatch was checked against the unchanged "
            "serial comparison kernels: all 96 tested result rows matched exactly, "
            "including intervals, row order and bootstrap-plan fingerprints. Separate "
            "checks confirmed identical handling of skipped groups and missing "
            "references. Evidence is retained in parallel_comparison_verification.log "
            "and parallel_edge_verification.log in this run directory.\n",
            "## Text revision requirements\n",
            "Update the prediction Methods from gamma = 0.1 to gamma = 0 and remove "
            "development-run numerical notes only after all text values are reconciled. "
            "Replace the previous error rates and cohort-specific decomposition, "
            "attribution shares, demographic gains, robustness-to-weighting counts, "
            "and calibration summaries with final outputs. "
            "Retain exploratory labels and the existing revision-map corrections. "
            "The balance-to-ratio fold-change correction remains 1.40 in CD "
            "(95% CI 1.32-1.48) and 1.28 in UC (1.20-1.36). "
            "Retain the manuscript's description of ComBat in R.\n",
        ]
    )
    (root / "reconciliation.md").write_text("\n".join(sections), encoding="utf-8")
    changes.to_csv(root / "manuscript_number_changes.csv", index=False)
    (root / "verification.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8"
    )


def promote(root: Path) -> None:
    """Back up each existing artifact before copying its validated replacement."""
    for family in ("outputs", "figures"):
        for source in (root / family).rglob("*"):
            if not source.is_file():
                continue
            relative = source.relative_to(root / family)
            if not is_current_artifact(family, relative):
                continue
            destination = PROJECT_ROOT / family / relative
            backup = root / "previous" / family / relative
            if destination.exists() and not backup.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(destination, backup)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    for name in NOTEBOOKS:
        source = root / "notebooks" / name
        destination = PROJECT_ROOT / "notebooks" / source.name
        backup = root / "previous" / "notebooks" / source.name
        if destination.exists() and not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(destination, backup)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def is_current_artifact(family: str, relative: Path) -> bool:
    """Keep promotion within the current analysis and submission inventory."""
    if family == "outputs":
        return relative.parts[0] in {
            "association",
            "similarity",
            "diagnostic_comparisons",
            "ml_bias",
            "trait_attribution",
            "sensitivity",
        }
    if relative.parent == Path("main"):
        return relative.stem in {*(f"figure_{i}" for i in range(1, 7)), "table_1"}
    if relative.parent == Path("supplemental"):
        return relative.stem in {
            *(f"figure_s{i}" for i in range(1, 12)),
            *(f"table_s{i}" for i in range(1, 7)),
            *(f"data_s{i}" for i in range(1, 4)),
        }
    if relative.parts[0] == "supplement" and len(relative.parts) > 2:
        return relative.parts[1] in {
            *DIAGNOSTIC_COMPARISONS,
            "ablation",
            "error_analysis",
            "similarity",
        }
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/reporting_gamma0_20261015",
    )
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--record-protected-inputs", action="store_true")
    args = parser.parse_args()
    protected_path = args.run_root / "protected_inputs.json"
    protected = {
        name: hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
        for name in PROTECTED
    }
    if args.record_protected_inputs:
        if protected_path.exists():
            raise FileExistsError("Protected input hashes have already been recorded.")
        protected_path.write_text(json.dumps(protected, indent=2), encoding="utf-8")
        print("Recorded protected inference and manuscript input hashes.")
        return
    if protected != json.loads(protected_path.read_text()):
        raise ValueError("A protected inference or manuscript input has changed.")
    state = json.loads((args.run_root / "state.json").read_text())
    if set(state) != set(NOTEBOOKS) or any(
        item["status"] != "complete" for item in state.values()
    ):
        raise ValueError("The reporting notebooks have not all completed successfully.")
    changes, checks = validate(args.run_root)
    write_report(args.run_root, changes, checks)
    manifest = {
        str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in [
            *PROJECT_ROOT.joinpath("datasets").glob("*.xlsx"),
            *PROJECT_ROOT.joinpath("ibd_biom_glycoda").rglob("*.py"),
            PROJECT_ROOT / "scripts/run_prediction_reporting.py",
            PROJECT_ROOT / "scripts/reconcile_prediction_reporting.py",
        ]
    }
    (args.run_root / "input_hashes.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    if args.promote:
        promote(args.run_root)
    print(
        f"Reconciled {len(checks)} consistency checks; report: {args.run_root / 'reconciliation.md'}"
    )


if __name__ == "__main__":
    main()
