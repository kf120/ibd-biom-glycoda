"""
@author: Konstantinos Flevaris
"""

import matplotlib.pyplot as plt

# Fixed Okabe-Ito assignments so a cohort, subgroup, or diagnosis has one color
# in every figure. Yellow is avoided: it disappears on white at print size.
OKABE_ITO_COHORTS = {"UK": "#0072B2", "US": "#E69F00", "IT": "#009E73", "NL": "#CC79A7"}
OKABE_ITO_SUBGROUPS = {
    "<40 | F": "#E69F00",
    ">40 | F": "#D55E00",
    "<40 | M": "#56B4E9",
    ">40 | M": "#0072B2",
}
OKABE_ITO_DISEASES = {
    "HC": "#009E73",
    "Non-IBD": "#009E73",
    "Control": "#56B4E9",
    "SC": "#56B4E9",
    "CD": "#D55E00",
    "UC": "#E69F00",
    "IBD": "#CC79A7",
}


def _hex_to_rgb(color: str) -> tuple[float, float, float]:
    return tuple(int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))  # type: ignore[return-value]


def create_rgb_palette(palette_name="okabe_ito"):
    """
    Create colorblind-friendly color palettes suitable for scientific figures.

    All palettes are designed to be distinguishable for people with color vision
    deficiencies.

    Parameters
    ----------
    palette_name : str
        Name of palette: 'okabe_ito', 'tol_bright', 'tol_muted', 'tol_light',
        'seaborn_colorblind',
        'grayscale'

    Returns
    -------
    colors_rgb : list of tuples
        List of (R, G, B) tuples in range [0, 1] for use with matplotlib

    References
    ----------
    - Okabe & Ito (2008): https://jfly.uni-koeln.de/color/
    - Paul Tol: https://personal.sron.nl/~pault/
    """

    palettes_rgb = {
        "okabe_ito": [
            (0.00, 0.45, 0.70),  # Blue
            (0.90, 0.60, 0.00),  # Orange
            (0.00, 0.60, 0.50),  # Bluish green
            (0.95, 0.90, 0.25),  # Yellow
            (0.35, 0.70, 0.90),  # Sky blue
            (0.80, 0.40, 0.00),  # Vermillion
            (0.80, 0.60, 0.70),  # Reddish purple
            (0.00, 0.00, 0.00),  # Black
        ],
        "tol_bright": [
            # Max 7 distinguishable colors; indices beyond this wrap and repeat.
            (0.27, 0.51, 0.71),  # Blue
            (0.89, 0.10, 0.11),  # Red
            (0.30, 0.69, 0.29),  # Green
            (0.60, 0.31, 0.64),  # Purple
            (1.00, 0.50, 0.00),  # Orange
            (1.00, 1.00, 0.20),  # Yellow
            (0.65, 0.34, 0.16),  # Brown
        ],
        "tol_muted": [
            # Max 9 distinguishable colors; indices beyond this wrap and repeat.
            (0.20, 0.13, 0.53),  # Indigo
            (0.33, 0.66, 0.41),  # Cyan
            (0.27, 0.67, 0.60),  # Teal
            (0.07, 0.47, 0.20),  # Green
            (0.60, 0.60, 0.20),  # Olive
            (0.87, 0.80, 0.47),  # Sand
            (0.80, 0.40, 0.47),  # Rose
            (0.53, 0.13, 0.33),  # Wine
            (0.67, 0.27, 0.60),  # Purple
        ],
        "tol_light": [
            # Max 9 distinguishable colors; indices beyond this wrap and repeat.
            (0.47, 0.71, 0.84),  # Light blue
            (0.99, 0.80, 0.67),  # Light orange
            (0.60, 0.89, 0.74),  # Light green
            (0.99, 0.93, 0.60),  # Light yellow
            (0.87, 0.69, 0.82),  # Light purple
            (0.99, 0.77, 0.76),  # Light pink
            (0.74, 0.74, 0.74),  # Light gray
            (0.80, 0.92, 0.77),  # Pale green
            (0.96, 0.96, 0.82),  # Pale yellow
        ],
        "seaborn_colorblind": [
            (0.00, 0.45, 0.70),  # Blue
            (0.90, 0.62, 0.00),  # Orange
            (0.00, 0.62, 0.45),  # Green
            (0.84, 0.37, 0.00),  # Red
            (0.34, 0.71, 0.91),  # Sky blue
            (0.80, 0.47, 0.65),  # Pink
        ],
        "grayscale": [
            (0.00, 0.00, 0.00),  # Black
            (0.25, 0.25, 0.25),  # Dark gray
            (0.50, 0.50, 0.50),  # Medium gray
            (0.75, 0.75, 0.75),  # Light gray
            (0.90, 0.90, 0.90),  # Very light gray
            (1.00, 1.00, 1.00),  # White
        ],
    }

    if palette_name not in palettes_rgb:
        available = ", ".join(sorted(palettes_rgb.keys()))
        raise ValueError(f"Unknown palette: '{palette_name}'. Choose from: {available}")

    return palettes_rgb[palette_name]


def create_cohort_colors(cohort_names, palette="okabe_ito"):
    """
    Generate consistent color mapping for cohorts.

    Parameters
    ----------
    cohort_names : list
        List of cohort names (e.g., ['IT', 'NL', 'UK', 'US'])
    palette : str
        RGB palette to use: 'okabe_ito', 'tol_bright', 'tol_muted', etc.

    Returns
    -------
    cohort_colors : dict
        Mapping of cohort names to RGB tuples
    """
    color_list = create_rgb_palette(palette)
    if palette == "okabe_ito":
        fixed = {
            name: _hex_to_rgb(OKABE_ITO_COHORTS[name])
            for name in cohort_names
            if name in OKABE_ITO_COHORTS
        }
        if len(fixed) == len(cohort_names):
            return fixed

    sorted_cohorts = sorted(cohort_names)

    cohort_colors = {}
    for i, cohort in enumerate(sorted_cohorts):
        cohort_colors[cohort] = color_list[i % len(color_list)]

    return cohort_colors


def create_subgroup_colors(subgroup_names, palette="okabe_ito"):
    """Generate consistent color mapping for cohort subgroups.

    Parameters
    ----------
    subgroup_names : list
        List of subgroup identifiers (e.g., ['<40_Male', '<40_Female']).
    palette : str
        RGB palette to use: 'okabe_ito', 'tol_bright', 'tol_muted', etc.

    Returns
    -------
    subgroup_colors : dict
        Mapping of subgroup names to RGB tuples.
    """
    color_list = create_rgb_palette(palette)
    if palette == "okabe_ito":
        fixed = {
            name: _hex_to_rgb(OKABE_ITO_SUBGROUPS[name])
            for name in subgroup_names
            if name in OKABE_ITO_SUBGROUPS
        }
        if len(fixed) == len(subgroup_names):
            return fixed

    sorted_subgroups = sorted(subgroup_names)

    subgroup_colors = {}
    for idx, subgroup in enumerate(sorted_subgroups):
        subgroup_colors[subgroup] = color_list[idx % len(color_list)]

    return subgroup_colors


def create_disease_colors(class_names, palette="okabe_ito"):
    """
    Generate consistent color mapping for disease classes.

    Uses semantic color assignments based on medical conventions:
    - Healthy/Control states use cooler colors (blue/green)
    - Inflammatory states use warmer colors (orange/red)
    - Intermediate states use middle colors (yellow)

    Parameters
    ----------
    class_names : list
        List of disease class names (e.g., ['HC', 'CD', 'UC', 'SC'])
    palette : str
        RGB palette to use: 'okabe_ito', 'tol_bright', 'tol_muted', etc.

    Returns
    -------
    disease_colors : dict
        Mapping of disease names to RGB tuples
    """
    color_list = create_rgb_palette(palette)

    if palette == "okabe_ito":
        color_mapping = {
            name: _hex_to_rgb(color) for name, color in OKABE_ITO_DISEASES.items()
        }

    elif palette == "tol_bright":
        color_mapping = {
            "HC": color_list[0],  # Blue
            "Non-IBD": color_list[2],  # Green
            "Control": color_list[0],  # Blue
            "SC": color_list[5],  # Yellow
            "IBD": color_list[4],  # Orange
            "CD": color_list[1],  # Red
            "UC": color_list[4],  # Orange
            "Unknown": color_list[6],  # Brown/Gray
        }

    elif palette == "tol_muted":
        color_mapping = {
            "HC": color_list[2],  # Teal
            "Non-IBD": color_list[3],  # Green
            "Control": color_list[1],  # Cyan
            "SC": color_list[5],  # Sand
            "IBD": color_list[6],  # Rose
            "CD": color_list[7],  # Wine
            "UC": color_list[8],  # Purple
            "Unknown": color_list[0],  # Indigo
        }

    elif palette == "wong":
        color_mapping = {
            "HC": color_list[3],  # Bluish green
            "Non-IBD": color_list[3],  # Bluish green
            "Control": color_list[5],  # Blue
            "SC": color_list[4],  # Yellow
            "IBD": color_list[1],  # Orange
            "CD": color_list[6],  # Vermillion
            "UC": color_list[1],  # Orange
            "Unknown": color_list[0],  # Black
        }

    else:
        color_mapping = {
            "HC": color_list[0],
            "Non-IBD": color_list[0],
            "Control": color_list[0],
            "SC": color_list[1],
            "IBD": color_list[2],
            "CD": color_list[3] if len(color_list) > 3 else color_list[2],
            "UC": color_list[4] if len(color_list) > 4 else color_list[2],
            "Unknown": color_list[-1],
        }

    disease_colors = {}
    for class_name in class_names:
        if class_name in color_mapping:
            disease_colors[class_name] = color_mapping[class_name]
        else:
            # Not in the semantic mapping: assign by sorted position instead.
            sorted_classes = sorted(class_names)
            idx = sorted_classes.index(class_name)
            disease_colors[class_name] = color_list[idx % len(color_list)]

    return disease_colors


def create_metric_colors(metric_names, palette="okabe_ito"):
    """
    Generate consistent color mapping for evaluation metrics.

    Assigns semantically meaningful colors to common ML/statistics metrics:
    - Performance metrics (AUROC, Accuracy) use prominent colors
    - Loss metrics (LogLoss, Brier) use distinct colors
    - Correlation metrics (MCC) use balanced colors

    Parameters
    ----------
    metric_names : list
        List of metric names (e.g., ['AUROC', 'MCC', 'LogLoss', 'Brier'])
    palette : str
        RGB palette to use: 'okabe_ito', 'tol_bright', 'tol_muted', etc.

    Returns
    -------
    metric_colors : dict
        Mapping of metric names to RGB tuples
    """
    color_list = create_rgb_palette(palette)

    if palette == "okabe_ito":
        color_mapping = {
            "AUROC": color_list[0],  # Blue
            "AUC": color_list[0],  # Blue
            "Accuracy": color_list[2],  # Bluish green
            "ACC": color_list[2],  # Bluish green
            "MCC": color_list[1],  # Orange
            "Kappa": color_list[1],  # Orange
            "LogLoss": color_list[5],  # Vermillion
            "Brier": color_list[6],  # Reddish purple
            "Loss": color_list[5],  # Vermillion
            "F1": color_list[3],  # Yellow
            "Precision": color_list[4],  # Sky blue
            "Recall": color_list[6],  # Reddish purple
            "Sensitivity": color_list[6],
            "Specificity": color_list[4],
            "R2": color_list[0],  # Blue
            "RMSE": color_list[5],  # Vermillion
            "MAE": color_list[5],  # Vermillion
        }

    elif palette == "tol_bright":
        color_mapping = {
            "AUROC": color_list[0],  # Blue
            "AUC": color_list[0],
            "Accuracy": color_list[2],  # Green
            "ACC": color_list[2],
            "MCC": color_list[4],  # Orange
            "Kappa": color_list[4],
            "LogLoss": color_list[1],  # Red
            "Brier": color_list[3],  # Purple
            "Loss": color_list[1],
            "F1": color_list[5],  # Yellow
            "Precision": color_list[0],
            "Recall": color_list[1],
            "Sensitivity": color_list[1],
            "Specificity": color_list[2],
            "R2": color_list[0],
            "RMSE": color_list[1],
            "MAE": color_list[6],  # Brown
        }

    elif palette == "tol_muted":
        color_mapping = {
            "AUROC": color_list[0],  # Indigo
            "AUC": color_list[0],
            "Accuracy": color_list[3],  # Green
            "ACC": color_list[3],
            "MCC": color_list[6],  # Rose
            "Kappa": color_list[6],
            "LogLoss": color_list[7],  # Wine
            "Brier": color_list[8],  # Purple
            "Loss": color_list[7],
            "F1": color_list[5],  # Sand
            "Precision": color_list[1],  # Cyan
            "Recall": color_list[2],  # Teal
            "Sensitivity": color_list[2],
            "Specificity": color_list[3],
            "R2": color_list[0],
            "RMSE": color_list[7],
            "MAE": color_list[6],
        }

    else:
        color_mapping = {
            "AUROC": color_list[0],
            "AUC": color_list[0],
            "Accuracy": color_list[1],
            "ACC": color_list[1],
            "MCC": color_list[2],
            "Kappa": color_list[2],
            "LogLoss": color_list[3],
            "Brier": color_list[4],
            "Loss": color_list[3],
            "F1": color_list[5] if len(color_list) > 5 else color_list[0],
            "Precision": color_list[0],
            "Recall": color_list[1],
            "Sensitivity": color_list[1],
            "Specificity": color_list[2],
            "R2": color_list[0],
            "RMSE": color_list[3],
            "MAE": color_list[4],
        }

    metric_colors = {}
    for metric in metric_names:
        if metric in color_mapping:
            metric_colors[metric] = color_mapping[metric]
        else:
            # Not in the semantic mapping: assign by sorted position instead.
            sorted_metrics = sorted(metric_names)
            idx = sorted_metrics.index(metric)
            metric_colors[metric] = color_list[idx % len(color_list)]

    return metric_colors


def create_model_colors(model_names, palette="okabe_ito"):
    """
    Generate consistent color mapping for machine learning models.

    Parameters
    ----------
    model_names : list
        List of model names (e.g., ['LR', 'SM', 'RF', 'XB]).
    palette : str
        RGB palette to use: 'okabe_ito', 'tol_bright', 'tol_muted', etc.
    Returns
    -------
    model_colors : dict
        Mapping of model names to RGB tuples.
    """
    color_list = create_rgb_palette(palette)
    standard_models = [
        "LR",
        "SM",
        "NB",
        "KNN",
        "SVM",
        "DT",
        "RF",
        "GB",
        "XB",
        "LGBM",
        "CAT",
    ]

    if palette == "okabe_ito":
        color_mapping = {
            "LR": color_list[0],
            "SM": color_list[3],
            "NB": color_list[4],
            "KNN": color_list[2],
            "SVM": color_list[6],
            "DT": color_list[1],
            "RF": color_list[4],
            "GB": color_list[7],
            "XB": color_list[5],
            "LGBM": color_list[3],
            "CAT": color_list[2],
        }
    elif palette == "tol_bright":
        color_mapping = {
            "LR": color_list[0],
            "SM": color_list[4],
            "NB": color_list[2],
            "KNN": color_list[5],
            "SVM": color_list[3],
            "DT": color_list[1],
            "RF": color_list[6],
            "GB": color_list[5],
            "XB": color_list[2],
            "LGBM": color_list[4],
            "CAT": color_list[1],
        }
    elif palette == "tol_muted":
        color_mapping = {
            "LR": color_list[0],
            "SM": color_list[5],
            "NB": color_list[2],
            "KNN": color_list[3],
            "SVM": color_list[6],
            "DT": color_list[7],
            "RF": color_list[8],
            "GB": color_list[1],
            "XB": color_list[2],
            "LGBM": color_list[5],
            "CAT": color_list[6],
        }
    else:
        color_mapping = {
            name: color_list[idx % len(color_list)]
            for idx, name in enumerate(standard_models)
        }

    model_colors = {}
    sorted_models = sorted(model_names)

    for model in model_names:
        if model in color_mapping:
            model_colors[model] = color_mapping[model]
        else:
            idx = sorted_models.index(model)
            model_colors[model] = color_list[idx % len(color_list)]
    return model_colors


def create_processor_colors(processor_names, palette="okabe_ito"):
    """
    Generate consistent color mapping for preprocessing methods.

    Parameters
    ----------
    processor_names : list
        List of preprocessing method names (e.g., ['Raw', 'CLR', 'ILR']).
    palette : str
        RGB palette to use: 'okabe_ito', 'tol_bright', 'tol_muted', etc.

    Returns
    -------
    processor_colors : dict
        Mapping of preprocessing method names to RGB tuples.
    """
    color_list = create_rgb_palette(palette)

    standard_processors = [
        "Raw",
        "Log2",
        "PQN",
        "CLR",
        "ILR",
        "Motif",
        "GlyCmp",
        "Traits",
    ]

    if palette == "okabe_ito":
        color_mapping = {
            "Raw": color_list[0],
            "Log2": color_list[3],
            "PQN": color_list[4],
            "CLR": color_list[2],
            "ILR": color_list[6],
            "Motif": color_list[1],
            "GlyCmp": color_list[5],
            "Traits": color_list[7],
        }

    elif palette == "tol_bright":
        color_mapping = {
            "Raw": color_list[0],
            "Log2": color_list[4],
            "PQN": color_list[2],
            "CLR": color_list[5],
            "ILR": color_list[3],
            "Motif": color_list[1],
            "GlyCmp": color_list[6],
        }

    elif palette == "tol_muted":
        color_mapping = {
            "Raw": color_list[0],
            "Log2": color_list[5],
            "PQN": color_list[2],
            "CLR": color_list[3],
            "ILR": color_list[6],
            "Motif": color_list[7],
            "GlyCmp": color_list[8],
            "Traits": color_list[1],
        }

    else:
        color_mapping = {
            name: color_list[idx % len(color_list)]
            for idx, name in enumerate(standard_processors)
        }

    processor_colors = {}
    sorted_processors = sorted(processor_names)

    for processor in processor_names:
        if processor in color_mapping:
            processor_colors[processor] = color_mapping[processor]
        else:
            idx = sorted_processors.index(processor)
            processor_colors[processor] = color_list[idx % len(color_list)]

    return processor_colors


def generate_semantic_colors(palette="okabe_ito", preview=True):
    """
    Create a visual preview of semantic color assignments for a given palette.

    Shows how diseases, metrics, and cohorts would be colored using the
    specified palette.

    Parameters
    ----------
    palette : str
        RGB palette to use: 'okabe_ito', 'tol_bright', 'tol_muted', etc.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure showing color assignments
    """

    diseases = ["HC", "SC", "Non-IBD", "CD", "UC", "IBD"]
    metrics = ["AUROC", "AUPRC", "LogLoss", "Brier"]
    cohorts = ["UK", "US", "IT", "NL"]
    subgroups = ["<40 | M", "<40 | F", ">40 | M", ">40 | F"]
    processors = ["Raw", "CLR", "GlyCmp"]
    models = ["LR", "XB"]

    disease_colors = create_disease_colors(diseases, palette=palette)
    metric_colors = create_metric_colors(metrics, palette=palette)
    cohort_colors = create_cohort_colors(cohorts, palette=palette)
    subgroup_colors = create_subgroup_colors(subgroups, palette=palette)
    processor_colors = create_processor_colors(processors, palette=palette)
    model_colors = create_model_colors(models, palette=palette)

    fig, axes = plt.subplots(6, 1, figsize=(8, 8))

    categories = [
        ("Disease Classes", diseases, disease_colors),
        ("Metrics", metrics, metric_colors),
        ("Cohorts", cohorts, cohort_colors),
        ("Processors", processors, processor_colors),
        ("Subgroups", subgroups, subgroup_colors),
        ("Models", models, model_colors),
    ]

    for ax, (title, items, colors) in zip(axes, categories, strict=True):
        for i, item in enumerate(items):
            color = colors[item]
            ax.add_patch(
                plt.Rectangle(
                    (i, 0), 1, 1, facecolor=color, edgecolor="white", linewidth=2
                )
            )
            ax.text(
                i + 0.5,
                0.5,
                item,
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round", facecolor="black", alpha=0.3),
            )

        ax.set_xlim(0, len(items))
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=12, fontweight="bold", loc="left", pad=10)

    fig.suptitle(
        f"Semantic Color Assignments: {palette}", fontsize=14, fontweight="bold", y=0.98
    )
    plt.tight_layout()
    if preview:
        plt.show()
    else:
        plt.close(fig)

    return (
        disease_colors,
        cohort_colors,
        metric_colors,
        subgroup_colors,
        processor_colors,
        model_colors,
    )
