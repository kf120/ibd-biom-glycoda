"""Regression tests for import-order independence across package boundaries.

The preprint-era ``domain_generalization`` -> ``plotting`` -> ``analysis`` ->
``subgroup_analysis`` -> ``domain_generalization`` chain was a real circular
import, previously only accidentally avoided because pytest's
full-suite collection happened to prime ``sys.modules`` in a working order.
Importing any one of these modules as the *first* thing in a fresh
interpreter reproduced it. A normal in-process test cannot catch a
regression here, since by the time it runs, an earlier test has already
primed ``sys.modules`` in a working order -- each case below is run in its
own subprocess so nothing is pre-imported.
"""

import subprocess
import sys

import pytest

FIRST_IMPORTS = [
    "from ibd_biom_glycoda.evaluation.metrics import compute_support",
    "import ibd_biom_glycoda.evaluation",
    "import ibd_biom_glycoda.plotting",
    "import ibd_biom_glycoda.analysis",
    "from ibd_biom_glycoda.evaluation.participant_diagnostics import adaptive_calibration_table",
    "from ibd_biom_glycoda.plotting.participant_assessment import plot_calibration_and_risk",
    "from ibd_biom_glycoda.data.diagnostic_comparisons import get_diagnostic_comparison",
    "from ibd_biom_glycoda.evaluation.error_analysis import build_participant_error_table",
    "from ibd_biom_glycoda.evaluation.local_recalibration import cross_fit_local_recalibration",
]


@pytest.mark.parametrize("statement", FIRST_IMPORTS)
def test_module_imports_cleanly_as_the_first_import_in_a_fresh_interpreter(statement):
    result = subprocess.run(
        [sys.executable, "-c", statement],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"`{statement}` failed as the first import in a fresh interpreter:\n{result.stderr}"
    )
