import pandas as pd

from ibd_biom_glycoda.data.dataset import generate_demographic_comparison


def test_cohort_counts_are_within_disease_group():
    df = pd.DataFrame(
        {
            "DISEASE": ["Control"] * 4 + ["Case"] * 2,
            "Cohort": ["UK", "UK", "UK", "US", "UK", "US"],
            "Age": [30, 40, 50, 60, 35, 45],
            "Sex": ["F", "M", "F", "M", "F", "M"],
        }
    )

    table = generate_demographic_comparison(
        df, by_disease=True, binary=True, cohort_order=["UK", "US"], show_pvalues=False
    )

    assert table.loc["Location - UK (n, %)", "Control"] == "3 (75.0%)"
    assert table.loc["Location - UK (n, %)", "Case"] == "1 (50.0%)"
