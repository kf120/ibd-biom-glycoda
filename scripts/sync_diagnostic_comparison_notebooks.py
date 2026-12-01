"""Regenerate the diagnostic comparison notebooks from their templates.

Two notebook families run one workflow per diagnostic comparison: prediction (template 03a,
copied to 03b-03d) and error analysis (template 05a, copied to 05b-05d). This
script copies each template's cells into the other notebooks of its family,
changing only:

- the ``DIAGNOSTIC_COMPARISON = ...`` line in the cell tagged ``diagnostic-comparison-parameters``;
- the title and description in the cell tagged ``diagnostic-comparison-title`` (both taken
  from ``ibd_biom_glycoda.data.diagnostic_comparisons``).

Copied notebooks have their outputs cleared, so run this before executing them,
not after.

Usage: ``python scripts/sync_diagnostic_comparison_notebooks.py``
"""

import copy
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# The package is not installed; notebooks add the project root the same way.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ibd_biom_glycoda.data.diagnostic_comparisons import (
    DiagnosticComparison,
    get_diagnostic_comparison,
)

NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
TITLE_TAG = "diagnostic-comparison-title"
PARAMETERS_TAG = "diagnostic-comparison-parameters"
_DIAGNOSTIC_COMPARISON_LINE = re.compile(
    r'^DIAGNOSTIC_COMPARISON = "[^"]*"$', re.MULTILINE
)


@dataclass(frozen=True)
class NotebookFamily:
    """A template notebook and the diagnostic comparison notebooks generated from it."""

    template: str
    notebooks: dict[str, str]
    title: Callable[[DiagnosticComparison], str]


FAMILIES = (
    NotebookFamily(
        template="03a_predictive_modeling_sc_ibd.ipynb",
        notebooks={
            "03a_predictive_modeling_sc_ibd.ipynb": "ibd_vs_sc",
            "03b_predictive_modeling_hc_ibd.ipynb": "ibd_vs_hc",
            "03c_predictive_modeling_non_ibd_ibd.ipynb": "ibd_vs_non_ibd",
            "03d_predictive_modeling_cd_uc.ipynb": "cd_vs_uc",
        },
        title=lambda diagnostic_comparison: (
            f"Cohort-held-out prediction: {diagnostic_comparison.title}"
        ),
    ),
    NotebookFamily(
        template="05a_error_analysis_sc_ibd.ipynb",
        notebooks={
            "05a_error_analysis_sc_ibd.ipynb": "ibd_vs_sc",
            "05b_error_analysis_hc_ibd.ipynb": "ibd_vs_hc",
            "05c_error_analysis_non_ibd_ibd.ipynb": "ibd_vs_non_ibd",
            "05d_error_analysis_cd_uc.ipynb": "cd_vs_uc",
        },
        title=lambda diagnostic_comparison: (
            f"Prediction error analysis: {diagnostic_comparison.title}"
        ),
    ),
)
# The prediction family, kept under its original names for existing callers.
TEMPLATE_NOTEBOOK = FAMILIES[0].template
DIAGNOSTIC_COMPARISON_NOTEBOOKS = FAMILIES[0].notebooks


def _source(cell: dict) -> str:
    source = cell["source"]
    return source if isinstance(source, str) else "".join(source)


def _set_source(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def _tags(cell: dict) -> list[str]:
    return cell.get("metadata", {}).get("tags", [])


def _tagged_cell(cells: list[dict], tag: str) -> dict:
    matches = [cell for cell in cells if tag in _tags(cell)]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one cell tagged {tag!r}, found {len(matches)}."
        )
    return matches[0]


def apply_diagnostic_comparison(
    notebook: dict,
    diagnostic_comparison_key: str,
    title: Callable[[DiagnosticComparison], str] = FAMILIES[0].title,
) -> dict:
    """Return a copy of ``notebook`` configured for ``diagnostic_comparison_key``.

    Parameters
    ----------
    title
        Builds the notebook heading from the diagnostic comparison definition.

    Raises
    ------
    KeyError
        If the diagnostic comparison is not registered.
    ValueError
        If the tagged cells are missing, duplicated, or malformed.
    """
    diagnostic_comparison = get_diagnostic_comparison(diagnostic_comparison_key)
    result = copy.deepcopy(notebook)
    cells = result["cells"]

    parameters = _tagged_cell(cells, PARAMETERS_TAG)
    text, n_replaced = _DIAGNOSTIC_COMPARISON_LINE.subn(
        f'DIAGNOSTIC_COMPARISON = "{diagnostic_comparison.key}"', _source(parameters)
    )
    if n_replaced != 1:
        raise ValueError(
            f"Expected one DIAGNOSTIC_COMPARISON line in the parameter cell, found {n_replaced}."
        )
    _set_source(parameters, text)

    title_cell = _tagged_cell(cells, TITLE_TAG)
    # The first two paragraphs are the title and diagnostic comparison description; the rest
    # describes the shared workflow and is kept verbatim.
    paragraphs = _source(title_cell).split("\n\n")
    if len(paragraphs) < 3 or not paragraphs[0].startswith("# "):
        raise ValueError(
            "The title cell must start with '# title', a description, then the workflow text."
        )
    _set_source(
        title_cell,
        "\n\n".join(
            [
                f"# {title(diagnostic_comparison)}",
                diagnostic_comparison.description,
                *paragraphs[2:],
            ]
        ),
    )
    return result


def _clear_outputs(notebook: dict) -> None:
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None


def _write(notebook: dict, path: Path) -> None:
    path.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    for family in FAMILIES:
        template = json.loads(
            (NOTEBOOK_DIR / family.template).read_text(encoding="utf-8")
        )
        for filename, diagnostic_comparison_key in family.notebooks.items():
            path = NOTEBOOK_DIR / filename
            notebook = apply_diagnostic_comparison(
                template, diagnostic_comparison_key, family.title
            )
            if filename != family.template:
                _clear_outputs(notebook)
            _write(notebook, path)
            print(f"{filename}: {diagnostic_comparison_key}")


if __name__ == "__main__":
    main()
