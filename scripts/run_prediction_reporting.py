"""Execute the final prediction notebooks in a staged, resumable reporting run."""

import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, TextIO, cast

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    "03a_predictive_modeling_sc_ibd.ipynb",
    "03b_predictive_modeling_hc_ibd.ipynb",
    "03c_predictive_modeling_non_ibd_ibd.ipynb",
    "03d_predictive_modeling_cd_uc.ipynb",
    "04_predictor_ablation_weighting.ipynb",
    "05a_error_analysis_sc_ibd.ipynb",
    "05b_error_analysis_hc_ibd.ipynb",
    "05c_error_analysis_non_ibd_ibd.ipynb",
    "05d_error_analysis_cd_uc.ipynb",
    "06_trait_attribution.ipynb",
    "07_manuscript_figures.ipynb",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def comparison_group(
    evaluate: Callable[..., pd.DataFrame], frame: pd.DataFrame, settings: dict[str, Any]
) -> pd.DataFrame:
    """Evaluate one original comparison stratum with its original bootstrap seed."""
    from threadpoolctl import threadpool_limits

    column = settings["comparison_column"]
    available = set(frame[column])
    requested = settings.get("candidate_values")
    if isinstance(requested, str):
        requested = (requested,)
    candidates = (
        [
            value
            for value in pd.unique(frame[column])
            if value != settings["reference_value"]
        ]
        if requested is None
        else [value for value in requested if value in available]
    )
    if not candidates or (
        settings.get("skip_missing_reference", False)
        and settings["reference_value"] not in available
    ):
        return pd.DataFrame()
    settings = {**settings, "candidate_values": candidates}
    with threadpool_limits(limits=1):
        try:
            return evaluate(frame, **settings)
        except ValueError as error:
            if (
                str(error)
                != "No candidate/reference configuration comparisons were found."
            ):
                raise
            return pd.DataFrame()


def parallel_comparisons(
    evaluate: Callable[..., pd.DataFrame],
    predictions: pd.DataFrame,
    *,
    n_jobs: int,
    **settings: Any,
) -> pd.DataFrame:
    """Dispatch unchanged scientific kernels over their independent strata."""
    from joblib import Parallel, delayed

    from ibd_biom_glycoda.evaluation.participant_predictions import (
        ANALYSIS_CONFIGURATION_COLUMNS,
    )

    requested = settings.get("candidate_values")
    if requested is not None:
        requested = (requested,) if isinstance(requested, str) else tuple(requested)
        settings = {**settings, "candidate_values": requested}
        if settings["reference_value"] in requested or not set(requested).issubset(
            set(predictions[settings["comparison_column"]])
        ):
            return evaluate(predictions, **settings)
    columns = [
        column
        for column in ANALYSIS_CONFIGURATION_COLUMNS
        if column not in {settings["comparison_column"], "threshold"}
    ]
    groups = [
        frame for _, frame in predictions.groupby(columns, dropna=False, sort=False)
    ]
    print(
        f"Evaluating {len(groups)} independent comparison groups ({n_jobs} workers)",
        flush=True,
    )
    tables = Parallel(n_jobs=n_jobs)(
        delayed(comparison_group)(evaluate, frame, settings) for frame in groups
    )
    tables = [table for table in tables if not table.empty]
    if not tables:
        return evaluate(predictions, **settings)
    return pd.concat(tables, ignore_index=True)


def configure() -> None:
    """Set reporting parameters in prediction notebooks, leaving inference intact."""
    for name in NOTEBOOKS:
        path = PROJECT_ROOT / "notebooks" / name
        notebook = json.loads(path.read_text(encoding="utf-8"))
        changed = False
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            updated = source.replace("REPORTING_RUN = False", "REPORTING_RUN = True")
            updated = updated.replace(
                "CLRProcessor(gamma=0.1,", "CLRProcessor(gamma=0.0,"
            )
            changed |= updated != source
            cell["source"] = updated.splitlines(keepends=True)
        if changed:
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    cell["outputs"] = []
                    cell["execution_count"] = None
            path.write_text(
                json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8",
            )
            print(f"Configured {name}", flush=True)


class Tee(io.TextIOBase):
    def __init__(self, target: TextIO, captured: io.StringIO):
        self.target, self.captured = target, captured

    def write(self, value: str) -> int:
        self.target.write(value)
        self.target.flush()
        return self.captured.write(value)

    def flush(self) -> None:
        self.target.flush()


def execute_notebook(name: str, run_root: Path, n_jobs: int) -> None:
    """Run code cells without a network kernel and save execution evidence."""
    sys.path[:0] = [str(PROJECT_ROOT), str(PROJECT_ROOT / "notebooks")]
    os.chdir(PROJECT_ROOT / "notebooks")
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt

    import ibd_biom_glycoda.config as config

    config.OUTPUT_DIR = run_root / "outputs"
    config.FIGURE_DIR = run_root / "figures"
    import ibd_biom_glycoda.evaluation.assessment as assessment

    for function_name in (
        "evaluate_configuration_comparisons",
        "evaluate_subgroup_gap_changes",
    ):
        original_evaluate = getattr(assessment, function_name)
        setattr(
            assessment,
            function_name,
            partial(parallel_comparisons, original_evaluate, n_jobs=n_jobs),
        )
    if name != "07_manuscript_figures.ipynb":
        import joblib

        import ibd_biom_glycoda.analysis.loco_cv as loco

        memory = joblib.Memory(run_root / "fit_cache", verbose=0)
        original_run = loco.process_one_loco_run
        cached_run = memory.cache(original_run)

        def process_with_cache(**kwargs: Any) -> Any:
            parameters = kwargs["processor"].get_params(deep=True)
            if any(
                getattr(value, "__name__", "") == "<lambda>"
                for value in parameters.values()
            ):
                return original_run(**kwargs)
            return cached_run(**kwargs)

        loco.process_one_loco_run = cast(Any, process_with_cache)
    path = PROJECT_ROOT / "notebooks" / name
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__", "display": lambda *args, **kwargs: None}
    count = 0
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if not source.strip():
            continue
        count += 1
        print(
            f"[{datetime.now(UTC).isoformat()}] {name} cell {index} START", flush=True
        )
        captured = io.StringIO()
        started = time.monotonic()
        try:
            with contextlib.redirect_stdout(Tee(sys.stdout, captured)):
                exec(compile(source, f"{name}:cell{index}", "exec"), namespace)
        except Exception:
            cell["outputs"] = [
                {
                    "output_type": "error",
                    "ename": "ExecutionError",
                    "evalue": str(sys.exception()),
                    "traceback": traceback.format_exc().splitlines(),
                }
            ]
            raise
        finally:
            cell["execution_count"] = count
            notebook.setdefault("metadata", {})["reporting_run"] = {
                "gamma": 0.0,
                "n_jobs": n_jobs,
                "last_cell": index,
                "updated_utc": datetime.now(UTC).isoformat(),
            }
            if not cell.get("outputs"):
                cell["outputs"] = [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": captured.getvalue().splitlines(keepends=True),
                    }
                ]
            destination = run_root / "notebooks" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8",
            )
        # Respect notebook settings in source; override only execution concurrency.
        if "N_JOBS" in namespace:
            namespace["N_JOBS"] = n_jobs
        plt.close("all")
        print(
            f"{name} cell {index} DONE ({time.monotonic() - started:.1f}s)", flush=True
        )


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/reporting_gamma0_20261015",
    )
    parser.add_argument("--n-jobs", type=int, default=10)
    parser.add_argument("--configure", action="store_true")
    parser.add_argument("--notebook", choices=NOTEBOOKS)
    args = parser.parse_args()
    if args.configure:
        configure()
        return
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.notebook:
        execute_notebook(args.notebook, root, args.n_jobs)
        return
    for directory in ("association", "similarity"):
        shutil.copytree(
            PROJECT_ROOT / "outputs" / directory,
            root / "outputs" / directory,
            dirs_exist_ok=True,
        )
    (root / "logs").mkdir(exist_ok=True)
    state_path = root / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    state = {name: entry for name, entry in state.items() if name in NOTEBOOKS}
    for name in NOTEBOOKS:
        fingerprint = digest(PROJECT_ROOT / "notebooks" / name)
        previous = state.get(name, {})
        if (
            previous.get("status") == "complete"
            and previous.get("source_sha256") == fingerprint
        ):
            print(f"Already complete: {name}", flush=True)
            continue
        started = time.monotonic()
        state[name] = {
            "status": "running",
            "source_sha256": fingerprint,
            "started_utc": datetime.now(UTC).isoformat(),
        }
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"START {name}", flush=True)
        with (root / "logs" / f"{Path(name).stem}.log").open(
            "w", encoding="utf-8"
        ) as log:
            result = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--run-root",
                    str(root),
                    "--n-jobs",
                    str(args.n_jobs),
                    "--notebook",
                    name,
                ],
                cwd=PROJECT_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        state[name].update(
            status="complete" if result.returncode == 0 else "failed",
            elapsed_seconds=time.monotonic() - started,
        )
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"{name} failed; see {root / 'logs'}.")
        print(f"DONE {name}: {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
