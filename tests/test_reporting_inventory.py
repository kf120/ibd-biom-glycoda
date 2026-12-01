"""Reporting must run without retired analyses or revive their staged artifacts."""

import ast
import json
from pathlib import Path

import pytest

from scripts import reconcile_prediction_reporting as reconcile
from scripts.run_prediction_reporting import NOTEBOOKS

ROOT = Path(__file__).parents[1]


def test_reporting_manifest_resolves_to_current_notebooks() -> None:
    assert len(NOTEBOOKS) == len(set(NOTEBOOKS)) == 11
    assert NOTEBOOKS[-1] == "07_manuscript_figures.ipynb"
    for name in NOTEBOOKS:
        path = ROOT / "notebooks" / name
        assert path.is_file(), name
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=name)


def test_promotion_does_not_revive_obsolete_staged_analyses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = tmp_path / "run"
    project = tmp_path / "project"
    monkeypatch.setattr(reconcile, "PROJECT_ROOT", project)
    retained = {
        "outputs/diagnostic_comparisons/ibd_vs_sc/subgroup_performance.csv",
        "outputs/ml_bias/predictor_ablation.csv",
        "figures/main/figure_6.pdf",
        "figures/supplemental/figure_s11.pdf",
        "figures/supplemental/table_s6.csv",
        "figures/supplemental/data_s3.xlsx",
        *(f"notebooks/{name}" for name in NOTEBOOKS),
    }
    obsolete = {
        "outputs/missing_information/gain_summary.csv",
        "figures/supplement/simulation/information_gain.pdf",
        "figures/supplemental/figure_s12.pdf",
        "notebooks/07_unmeasured_predictor_simulation.ipynb",
        "notebooks/08_manuscript_figures.ipynb",
    }
    for name in retained | obsolete:
        source = run / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("replacement", encoding="utf-8")
    existing = project / "figures/main/figure_6.pdf"
    existing.parent.mkdir(parents=True)
    existing.write_text("previous", encoding="utf-8")

    reconcile.promote(run)

    for name in retained:
        assert (project / name).read_text(encoding="utf-8") == "replacement"
    for name in obsolete:
        assert not (project / name).exists(), name
    assert (run / "previous/figures/main/figure_6.pdf").read_text(
        encoding="utf-8"
    ) == "previous"
