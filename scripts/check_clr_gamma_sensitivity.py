"""Compare CLR gamma on the primary diagnostic comparison without changing manuscript outputs."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ibd_biom_glycoda.analysis.loco_cv import run_loco_cv
from ibd_biom_glycoda.analysis.pipelines import make_preprocessors
from ibd_biom_glycoda.config import DATASETS_DIR, OUTPUT_DIR
from ibd_biom_glycoda.data.dataset import load_dataset_excel
from ibd_biom_glycoda.data.diagnostic_comparisons import (
    get_diagnostic_comparison,
    prepare_diagnostic_comparison_dataset,
)
from ibd_biom_glycoda.data.transformations import CLRProcessor
from ibd_biom_glycoda.evaluation.assessment import (
    AssessmentSpecification,
    ConfigurationComparisonSpec,
    SubgroupContrastSpec,
    SubgroupGapChangeSpec,
    assess_loco_results,
)
from ibd_biom_glycoda.evaluation.error_analysis import (
    build_participant_error_table,
    decompose_group_error_gaps,
)

SEEDS = [0, 17, 42, 1000, 1997]
METRICS = (
    "AUROC",
    "LogLoss",
    "Brier",
    "CalibrationIntercept",
    "CalibrationSlope",
    "Sensitivity",
    "Specificity",
    "FNR",
    "FPR",
)
LR_PARAMETERS = {"C": 0.1, "penalty": "l2", "solver": "saga", "max_iter": 1000}


def verify_splits(results: dict) -> list[dict]:
    """Check identical participant order, outcomes, and folds for both gammas."""
    records = []
    for cohort, pipelines in results["raw"].items():
        for seed, reference, candidate in zip(
            SEEDS, pipelines["LR+CLR"], pipelines["LR+CLR0"], strict=True
        ):
            for split in ("train", "val_in", "test_in", "test_out"):
                fields = (
                    f"participant_id_{split}",
                    f"{split}_true",
                    f"{split}_fold_id",
                )
                for field in fields:
                    np.testing.assert_array_equal(reference[field], candidate[field])
                payload = json.dumps(
                    {field: np.asarray(reference[field]).tolist() for field in fields}
                ).encode()
                records.append(
                    {
                        "cohort": cohort,
                        "seed": seed,
                        "split": split,
                        "n_rows": len(reference[fields[0]]),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                )
    return records


def verify_baseline(predictions: pd.DataFrame, destination: Path) -> dict:
    """Require the gamma=0 held-out predictions to reproduce the saved primary run.

    The primary reporting pipeline ``LR+CLR`` uses gamma 0. In this script the
    gamma-0 arm is labeled ``LR+CLR0`` and the gamma-0.1 arm ``LR+CLR``; notebook
    07 relabels both when it builds Data S2.
    """
    keys = ["participant_id", "held_out_cohort"]
    saved = pd.read_csv(OUTPUT_DIR / "diagnostic_comparisons/ibd_vs_sc/predictions.csv")
    saved = saved.loc[saved["pipeline"].eq("LR+CLR") & saved["split"].eq("test_out")]
    replay = predictions.loc[predictions["pipeline"].eq("LR+CLR0")]
    joined = saved.merge(
        replay,
        on=keys,
        suffixes=("_saved", "_replay"),
        validate="one_to_one",
        how="outer",
        indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Baseline participant identities differ from the saved run.")
    differences = {}
    for column in ("predicted_probability", "threshold"):
        previous = joined[f"{column}_saved"].to_numpy()
        current = joined[f"{column}_replay"].to_numpy()
        differences[column] = float(np.max(np.abs(previous - current)))
        np.testing.assert_allclose(current, previous, rtol=0, atol=1e-10)
    result = {"n_participants": len(joined), "max_absolute_difference": differences}
    (destination / "baseline_reproduction.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR / "sensitivity/clr_gamma"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    diagnostic_comparison = get_diagnostic_comparison("ibd_vs_sc")
    dataset = DATASETS_DIR / "ibd_biom_prospective_dataset_baseline.xlsx"
    source = load_dataset_excel(dataset.name, data_dir=DATASETS_DIR)
    frame, peaks = prepare_diagnostic_comparison_dataset(source, diagnostic_comparison)
    processors = make_preprocessors(
        {
            "CLR": CLRProcessor(gamma=0.1, seed=0),
            "CLR0": CLRProcessor(gamma=0.0, seed=0),
        },
        ["CLR", "CLR0"],
        with_scaler=True,
    )
    results = run_loco_cv(
        df=frame,
        feature_cols=peaks,
        loco_test_cohorts=list(diagnostic_comparison.cohorts),
        selected_seeds=SEEDS,
        scaled_procs=processors,
        model_keys=["LR"],
        model_parameters={"LR": LR_PARAMETERS},
        pipeline_keys=["LR+CLR", "LR+CLR0"],
        n_folds=5,
        n_jobs=args.n_jobs,
        use_full_stratification_inner_cv=True,
        weight_strategy="none",
        predictor_set="gp_demographic",
    )
    split_records = verify_splits(results)
    pd.DataFrame(split_records).to_csv(
        args.output_dir / "matched_splits.csv", index=False
    )
    joblib.dump(results, args.output_dir / "loco_results.joblib", compress=3)
    comparison = ConfigurationComparisonSpec(
        "pipeline",
        "LR+CLR",
        ("LR+CLR0",),
        metrics=METRICS,
    )
    sex_contrast = SubgroupContrastSpec("sex", "F", "M", metrics=("FNR", "FPR"))
    specification = AssessmentSpecification(
        metrics=METRICS,
        subgroup_dimensions=("sex",),
        configuration_comparisons=(comparison,),
        subgroup_contrasts=(sex_contrast,),
        subgroup_gap_changes=(SubgroupGapChangeSpec(comparison, (sex_contrast,)),),
        n_bootstrap=args.n_bootstrap,
        bootstrap_random_state=42,
        n_jobs=args.n_jobs,
    )
    print("Assessing paired held-out predictions...", flush=True)
    assessment = assess_loco_results(
        results,
        diagnostic_comparison=diagnostic_comparison.key,
        predictor_set="gp_demographic",
        weight_strategy="none",
        specification=specification,
        operating_point=diagnostic_comparison.operating_point,
        splits=("test_out",),
    )
    for name in (
        "predictions",
        "subgroup_performance",
        "subgroup_gaps",
        "configuration_comparisons",
        "subgroup_gap_changes",
        "operating_thresholds",
    ):
        getattr(assessment, name).to_csv(args.output_dir / f"{name}.csv", index=False)
    reproduction = verify_baseline(assessment.predictions, args.output_dir)
    print(f"Baseline reproduced: {reproduction}", flush=True)
    errors = build_participant_error_table(assessment.prediction_components)
    decomposition = decompose_group_error_gaps(
        errors,
        n_bootstrap=args.n_bootstrap,
        random_state=42,
    )
    decomposition.to_csv(args.output_dir / "group_error_decomposition.csv", index=False)
    provenance = {
        "diagnostic_comparison": diagnostic_comparison.key,
        "seeds": SEEDS,
        "inner_folds": 5,
        "gamma_by_pipeline": {"LR+CLR": 0.1, "LR+CLR0": 0.0},
        "lr_parameters": LR_PARAMETERS,
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "packages": {
            name: version(name)
            for name in ("numpy", "pandas", "scikit-learn", "glycowork", "scipy")
        },
        "assessment": asdict(assessment.provenance),
        "scope": "Supplied batch-corrected data used unchanged; no ComBat performed.",
        "uncertainty": "Paired participant bootstrap conditional on fitted models and thresholds.",
    }
    (args.output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, default=str), encoding="utf-8"
    )
    overall = assessment.subgroup_performance.query("subgroup_dimension == 'overall'")
    print(
        overall.pivot(
            index=["held_out_cohort", "pipeline"], columns="metric", values="estimate"
        )
        .round(4)
        .to_string()
    )
    print(f"Saved sensitivity results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
