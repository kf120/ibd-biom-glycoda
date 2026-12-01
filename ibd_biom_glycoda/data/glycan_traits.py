"""Annotation of the 24 IgG glycan peaks and the trait balances built on it.

Every annotated fact used downstream comes from one place: the Oxford name of
each glycan peak (GP), as listed in Table S1. glycowork converts each name
to its structure, which gives the annotated attributes (antennae,
galactoses, sialic acids, core fucose, bisecting GlcNAc), and every peak
group and trait balance is derived from those attributes instead of being
listed by hand.

A trait balance is a unit-norm, zero-sum direction in CLR space, so its value
is a log-ratio between groups of peaks: it describes a combined, relative
change across several glycans and is unaffected by closure. Two kinds are used:

- **Group balances** contrast two disjoint peak groups, e.g. agalactosylated
  against galactosylated peaks (one isometric log-ratio node).
- **Matched balances** isolate one glycan feature. Peaks are grouped into
  strata that agree on every other attribute, so each node contrasts glycans
  that differ only in that feature (e.g. A2G2 against FA2G2 for core fucose).
  The nodes have disjoint supports, and their normalized sum is the balance.

Two exclusions are fixed here, before any result is seen:

- GP20 has no resolved structure and belongs to no balance.
- Galactose arm position (the a6/a3 isomers GP8/GP9 and GP10/GP11) is not
  analyzed: isomers are pooled within their stratum.

GP5 (M5) is high-mannose; it enters only the high-mannose balance.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby

import numpy as np
import pandas as pd
from glycowork.glycan_data.loader import motif_list
from glycowork.motif.annotate import annotate_glycan
from glycowork.motif.graph import subgraph_isomorphism
from glycowork.motif.processing import oxford_to_iupac
from glycowork.motif.tokenization import glycan_to_composition
from scipy.linalg import helmert

__all__ = [
    "AGALACTOSYLATED_PEAKS",
    "GALACTOSYLATED_PEAKS",
    "NEUTRAL_G1_PEAKS",
    "NEUTRAL_G2_PEAKS",
    "OXFORD_NAMES",
    "PEAK_ANNOTATIONS",
    "PEAK_COLUMNS",
    "SIALYLATED_PEAKS",
    "TRAIT_BALANCES",
    "PeakAnnotation",
    "TraitBalance",
    "amalgamated_balance_frame",
    "heterogeneity_contrast_frame",
    "node_balance_frame",
    "parse_oxford_name",
    "percentage_trait_frame",
    "summed_logratio_frame",
    "trait_balance_frame",
    "trait_balance_inner_products",
    "weighted_balance_frame",
]

# Table S1. ``None`` marks a peak without a resolved structure.
OXFORD_NAMES: Mapping[str, str | None] = {
    "GP1": "FA1",
    "GP2": "A2",
    "GP3": "A2B",
    "GP4": "FA2",
    "GP5": "M5",
    "GP6": "FA2B",
    "GP7": "A2G1",
    "GP8": "FA2[6]G1",
    "GP9": "FA2[3]G1",
    "GP10": "FA2[6]BG1",
    "GP11": "FA2[3]BG1",
    "GP12": "A2G2",
    "GP13": "A2BG2",
    "GP14": "FA2G2",
    "GP15": "FA2BG2",
    "GP16": "FA2G1S1",
    "GP17": "A2G2S1",
    "GP18": "FA2G2S1",
    "GP19": "FA2BG2S1",
    "GP20": None,
    "GP21": "A2G2S2",
    "GP22": "A2BG2S2",
    "GP23": "FA2G2S2",
    "GP24": "FA2BG2S2",
}


def _column_name(peak: str, oxford: str | None) -> str:
    # The analysis tables name each peak "<GP>_<Oxford>", with brackets
    # replaced by underscores and "_" standing in for an unresolved name.
    suffix = "_" if oxford is None else oxford.replace("[", "_").replace("]", "_")
    return f"{peak}_{suffix}"


PEAK_COLUMNS: Mapping[str, str] = {
    peak: _column_name(peak, oxford) for peak, oxford in OXFORD_NAMES.items()
}
"""Analysis-table column for each GP, e.g. ``"GP8"`` -> ``"GP8_FA2_6_G1"``."""

# glycowork's curated motif definitions, with their terminus constraints.
_STRUCTURAL_MOTIFS = motif_list[
    motif_list["motif_name"].isin(("core_fucose", "bisectingGlcNAc"))
]
_SUPPORTED_MONOSACCHARIDES = frozenset({"Hex", "HexNAc", "dHex", "Neu5Ac"})
_GALACTOSYLATED_ARMS = {
    6: "Gal(b1-?)GlcNAc(b1-2)Man(a1-6)Man",
    3: "Gal(b1-?)GlcNAc(b1-2)Man(a1-3)Man",
}


@dataclass(frozen=True)
class PeakAnnotation:
    """Annotated attributes of one glycan peak, derived from its Oxford name.

    ``kind`` is ``"complex"``, ``"high_mannose"``, or ``"unannotated"``; the
    count and flag attributes are ``None`` unless the peak is complex.
    ``galactose_arm`` records the a6/a3 isomer label but is not used by any
    balance.
    """

    peak: str
    column: str
    oxford: str | None
    kind: str
    antennae: int | None = None
    galactoses: int | None = None
    sialic_acids: int | None = None
    core_fucose: bool | None = None
    bisecting: bool | None = None
    galactose_arm: int | None = None


def parse_oxford_name(peak: str, oxford: str | None) -> PeakAnnotation:
    """Annotate an Oxford name from its glycowork structure.

    glycowork converts the name to an IUPAC-condensed structure, and every
    attribute is read from that structure: monosaccharide counts from its
    composition, core fucose and bisecting GlcNAc from glycowork's motif
    definitions, and the galactosylated arm by subgraph matching.
    ``oxford_to_iupac`` also converts names that describe no valid glycan,
    so the structure is checked before it is annotated.

    Raises
    ------
    ValueError
        If glycowork cannot convert the name, or the structure is not a
        high-mannose glycan or a mono- or biantennary complex glycan whose
        extra hexoses are antennary galactoses, whose sialic acids are on
        galactose, whose only fucose is core fucose, and whose bracketed
        arm label resolves to one galactosylated arm.
    """
    column = _column_name(peak, oxford)
    if oxford is None:
        return PeakAnnotation(peak, column, None, "unannotated")
    try:
        iupac = oxford_to_iupac(oxford)
        composition = glycan_to_composition(iupac)
    except Exception as error:
        raise ValueError(f"{peak}: unsupported Oxford name {oxford!r}.") from error
    if not composition.keys() <= _SUPPORTED_MONOSACCHARIDES:
        raise ValueError(f"{peak}: {oxford!r} contains unsupported monosaccharides.")
    hexoses = composition.get("Hex", 0)
    hexnacs = composition.get("HexNAc", 0)
    fucoses = composition.get("dHex", 0)
    sialic_acids = composition.get("Neu5Ac", 0)
    if hexnacs == 2:
        if composition.keys() != {"Hex", "HexNAc"} or subgraph_isomorphism(
            iupac, "Gal"
        ):
            raise ValueError(
                f"{peak}: high-mannose name {oxford!r} has complex-type features."
            )
        return PeakAnnotation(peak, column, oxford, "high_mannose")

    motifs = annotate_glycan(iupac, motifs=_STRUCTURAL_MOTIFS).iloc[0]
    core_fucose = bool(motifs["core_fucose"])
    bisecting = bool(motifs["bisectingGlcNAc"])
    antennae = hexnacs - 2 - int(bisecting)
    galactoses = subgraph_isomorphism(iupac, "Gal(b1-?)GlcNAc", count=True)
    if fucoses != int(core_fucose):
        raise ValueError(f"{peak}: {oxford!r} has fucose outside the core.")
    if antennae not in (1, 2):
        raise ValueError(f"{peak}: {oxford!r} is not mono- or biantennary.")
    if hexoses - 3 != galactoses:
        raise ValueError(f"{peak}: {oxford!r} has hexoses that are not antennary Gal.")
    if subgraph_isomorphism(iupac, "Neu5Ac(a2-?)Gal", count=True) != sialic_acids:
        raise ValueError(f"{peak}: {oxford!r} has sialic acids not on galactose.")
    arms = [
        arm
        for arm, motif in _GALACTOSYLATED_ARMS.items()
        if subgraph_isomorphism(iupac, motif)
    ]
    galactose_arm = arms[0] if len(arms) == 1 else None
    if "[" in oxford and galactose_arm is None:
        raise ValueError(f"{peak}: the arm label in {oxford!r} is not resolved.")
    return PeakAnnotation(
        peak,
        column,
        oxford,
        "complex",
        antennae=antennae,
        galactoses=galactoses,
        sialic_acids=sialic_acids,
        core_fucose=core_fucose,
        bisecting=bisecting,
        galactose_arm=galactose_arm,
    )


PEAK_ANNOTATIONS: tuple[PeakAnnotation, ...] = tuple(
    parse_oxford_name(peak, oxford) for peak, oxford in OXFORD_NAMES.items()
)
_COMPLEX = tuple(s for s in PEAK_ANNOTATIONS if s.kind == "complex")


def _columns(annotations: Sequence[PeakAnnotation]) -> tuple[str, ...]:
    return tuple(a.column for a in annotations)


AGALACTOSYLATED_PEAKS = _columns([s for s in _COMPLEX if s.galactoses == 0])
GALACTOSYLATED_PEAKS = _columns([s for s in _COMPLEX if (s.galactoses or 0) > 0])
NEUTRAL_G1_PEAKS = _columns(
    [s for s in _COMPLEX if s.sialic_acids == 0 and s.galactoses == 1]
)
NEUTRAL_G2_PEAKS = _columns(
    [s for s in _COMPLEX if s.sialic_acids == 0 and s.galactoses == 2]
)
SIALYLATED_PEAKS = _columns([s for s in _COMPLEX if (s.sialic_acids or 0) > 0])
_MONOSIALYLATED_PEAKS = _columns([s for s in _COMPLEX if s.sialic_acids == 1])
_DISIALYLATED_PEAKS = _columns([s for s in _COMPLEX if s.sialic_acids == 2])
_HIGH_MANNOSE_PEAKS = _columns(
    [s for s in PEAK_ANNOTATIONS if s.kind == "high_mannose"]
)


Node = tuple[tuple[str, ...], tuple[str, ...]]


def _node_vector(
    numerator: Sequence[str], denominator: Sequence[str], columns: list[str]
) -> np.ndarray:
    r, s = len(numerator), len(denominator)
    vector = np.zeros(len(columns))
    vector[[columns.index(peak) for peak in numerator]] = np.sqrt(s / (r * (r + s)))
    vector[[columns.index(peak) for peak in denominator]] = -np.sqrt(r / (s * (r + s)))
    return vector


@dataclass(frozen=True)
class TraitBalance:
    """A unit-norm, zero-sum log-ratio direction defined by the glycan annotation.

    The direction is the normalized sum of its isometric log-ratio nodes. A
    positive value means the numerator glycans are relatively more abundant.
    Balances sharing a ``family`` are tested jointly.
    """

    name: str
    family: str
    label: str
    description: str
    nodes: tuple[Node, ...]

    def __post_init__(self) -> None:
        if not self.nodes:
            raise ValueError(f"Balance {self.name!r} has no nodes.")
        used: set[str] = set()
        for numerator, denominator in self.nodes:
            if not numerator or not denominator:
                raise ValueError(f"Balance {self.name!r} has an empty node group.")
            peaks = (*numerator, *denominator)
            if len(set(peaks)) != len(peaks):
                raise ValueError(f"Balance {self.name!r} repeats a peak within a node.")
            if used.intersection(peaks):
                # Disjoint node supports keep the nodes orthonormal, so the
                # balance is their equally weighted, scaled sum.
                raise ValueError(f"Balance {self.name!r} has nodes sharing peaks.")
            used.update(peaks)

    @property
    def peaks(self) -> tuple[str, ...]:
        """Every peak the balance uses, numerator and denominator alike."""
        return tuple(peak for node in self.nodes for group in node for peak in group)

    def vector(self, columns: Sequence[str]) -> np.ndarray:
        """Return the unit CLR direction over ``columns``; unused peaks get 0.

        Raises
        ------
        KeyError
            If a peak of the balance is not among ``columns``.
        """
        columns = list(columns)
        missing = [peak for peak in self.peaks if peak not in columns]
        if missing:
            raise KeyError(
                f"Balance {self.name!r} needs peaks absent from the data: {missing}."
            )
        vector = np.sum(
            [
                _node_vector(numerator, denominator, columns)
                for numerator, denominator in self.nodes
            ],
            axis=0,
        )
        return vector / np.linalg.norm(vector)

    @property
    def numerator_peaks(self) -> tuple[str, ...]:
        """Every numerator peak, pooled over nodes."""
        return tuple(peak for numerator, _ in self.nodes for peak in numerator)

    @property
    def denominator_peaks(self) -> tuple[str, ...]:
        """Every denominator peak, pooled over nodes."""
        return tuple(peak for _, denominator in self.nodes for peak in denominator)

    def unit_vector(self, columns: Sequence[str]) -> np.ndarray:
        """Alias of :meth:`vector`, the interface of the error-analysis directions."""
        return self.vector(columns)

    def balance(self, compositions: pd.DataFrame) -> pd.Series:
        """Balance values in natural-log units, the error-analysis convention."""
        return self.values(compositions, log_base=np.e)

    def percentage(self, compositions: pd.DataFrame) -> pd.Series:
        """Conventional derived trait: numerator share of the balance's peaks, in percent.

        It uses exactly the balance's peaks, so it differs from :meth:`values`
        only in aggregation: an arithmetic share of summed abundances instead
        of a log-ratio of geometric means. Both increase when the numerator
        glycans become relatively more abundant.

        Raises
        ------
        KeyError
            If a peak of the balance is missing.
        ValueError
            If a used peak is negative or not finite.
        """
        missing = [peak for peak in self.peaks if peak not in compositions]
        if missing:
            raise KeyError(
                f"Balance {self.name!r} needs peaks absent from the data: {missing}."
            )
        used = compositions[list(self.peaks)].to_numpy(dtype=float)
        if not np.isfinite(used).all() or (used < 0).any():
            raise ValueError(
                f"Balance {self.name!r}: peaks must be finite and non-negative."
            )
        numerator = compositions[list(self.numerator_peaks)].sum(axis=1)
        return (100 * numerator / compositions[list(self.peaks)].sum(axis=1)).rename(
            self.name
        )

    def values(self, compositions: pd.DataFrame, *, log_base: float = 2.0) -> pd.Series:
        """Return each row's balance value in units of ``log_base``.

        Only the balance's own peaks are read, so the value does not depend on
        which other peaks are present (subcompositional coherence).

        Raises
        ------
        KeyError
            If a peak of the balance is missing.
        ValueError
            If a used peak is not finite and strictly positive.
        """
        missing = [peak for peak in self.peaks if peak not in compositions]
        if missing:
            raise KeyError(
                f"Balance {self.name!r} needs peaks absent from the data: {missing}."
            )
        used = compositions[list(self.peaks)].to_numpy(dtype=float)
        if not np.isfinite(used).all() or (used <= 0).any():
            raise ValueError(
                f"Balance {self.name!r}: peaks must be finite and strictly positive."
            )
        logs = np.log(used) / np.log(log_base)
        return pd.Series(
            logs @ self.vector(self.peaks), index=compositions.index, name=self.name
        )


def _group_node(
    numerator: Sequence[str], denominator: Sequence[str]
) -> tuple[Node, ...]:
    return ((tuple(numerator), tuple(denominator)),)


def _matched_nodes(attribute: str, numerator_value: bool) -> tuple[Node, ...]:
    """Nodes contrasting complex glycans that differ only in ``attribute``.

    Strata agree on antennae, galactoses, sialic acids, and the other of core
    fucose and bisection; arm isomers are pooled. Strata lacking either level
    of the attribute contribute no node.
    """
    other = {"core_fucose": "bisecting", "bisecting": "core_fucose"}[attribute]

    def stratum(s: PeakAnnotation) -> tuple:
        return (s.antennae, s.galactoses, s.sialic_acids, getattr(s, other))

    nodes = []
    for _, group in groupby(sorted(_COMPLEX, key=stratum), key=stratum):
        members = list(group)
        numerator = _columns(
            [s for s in members if getattr(s, attribute) == numerator_value]
        )
        denominator = _columns(
            [s for s in members if getattr(s, attribute) != numerator_value]
        )
        if numerator and denominator:
            nodes.append((numerator, denominator))
    return tuple(nodes)


TRAIT_BALANCES: tuple[TraitBalance, ...] = (
    TraitBalance(
        "agalactosylated_vs_galactosylated",
        "galactosylation",
        "G0 vs galactosylated",
        "Agalactosylated (G0) versus all mono- and digalactosylated complex glycans",
        _group_node(AGALACTOSYLATED_PEAKS, GALACTOSYLATED_PEAKS),
    ),
    TraitBalance(
        "neutral_g2_vs_g1",
        "galactosylation",
        "Neutral G2 vs G1",
        "Neutral digalactosylated (G2) versus neutral monogalactosylated (G1) glycans",
        _group_node(NEUTRAL_G2_PEAKS, NEUTRAL_G1_PEAKS),
    ),
    TraitBalance(
        "sialylated_vs_neutral_galactosylated",
        "sialylation",
        "Sialylated vs neutral",
        "Sialylated versus neutral galactosylated glycans",
        _group_node(SIALYLATED_PEAKS, NEUTRAL_G1_PEAKS + NEUTRAL_G2_PEAKS),
    ),
    TraitBalance(
        "disialylated_vs_monosialylated",
        "sialylation_degree",
        "S2 vs S1",
        "Disialylated (S2) versus monosialylated (S1) glycans",
        _group_node(_DISIALYLATED_PEAKS, _MONOSIALYLATED_PEAKS),
    ),
    TraitBalance(
        "afucosylated_vs_fucosylated",
        "core_fucosylation",
        "Afucosylation",
        "Afucosylated versus core-fucosylated glycans, matched on antennae, "
        "galactoses, sialic acids, and bisection",
        _matched_nodes("core_fucose", numerator_value=False),
    ),
    TraitBalance(
        "bisected_vs_nonbisected",
        "bisection",
        "Bisection",
        "Bisected versus non-bisected glycans, matched on antennae, galactoses, "
        "sialic acids, and core fucose",
        _matched_nodes("bisecting", numerator_value=True),
    ),
    TraitBalance(
        "high_mannose_vs_complex",
        "high_mannose",
        "M5 vs complex",
        "High-mannose (M5) versus all annotated complex glycans",
        _group_node(_HIGH_MANNOSE_PEAKS, _columns(_COMPLEX)),
    ),
)


def trait_balance_frame(
    compositions: pd.DataFrame,
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
    *,
    log_base: float = 2.0,
) -> pd.DataFrame:
    """Return one column per balance, in units of ``log_base``, indexed like ``compositions``."""
    return pd.concat(
        [balance.values(compositions, log_base=log_base) for balance in balances],
        axis=1,
    )


def percentage_trait_frame(
    compositions: pd.DataFrame,
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
    *,
    suffix: str = "_pct",
) -> pd.DataFrame:
    """Return each balance's conventional percentage trait, named ``<balance><suffix>``."""
    return pd.concat(
        [
            balance.percentage(compositions).rename(f"{balance.name}{suffix}")
            for balance in balances
        ],
        axis=1,
    )


def summed_logratio_frame(
    compositions: pd.DataFrame,
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
    *,
    log_base: float = 2.0,
    suffix: str = "_slr",
) -> pd.DataFrame:
    """Each balance's conventional trait as a summed log-ratio (SLR), named ``<balance><suffix>``.

    The value is ``log(sum of numerator peaks / sum of denominator peaks)``
    over all of the balance's peaks, pooled across its nodes: the logit of
    :meth:`TraitBalance.percentage`, and the amalgamation log-ratio of
    Aitchison and of Greenacre et al. (2023). It reads only the balance's own
    peaks, so it is unaffected by closure and by any other peak.

    Raises
    ------
    KeyError
        If a peak of a balance is missing.
    ValueError
        If a used peak is not finite and strictly positive.
    """
    columns = []
    for balance in balances:
        missing = [peak for peak in balance.peaks if peak not in compositions]
        if missing:
            raise KeyError(
                f"Balance {balance.name!r} needs peaks absent from the data: {missing}."
            )
        used = compositions[list(balance.peaks)].to_numpy(dtype=float)
        if not np.isfinite(used).all() or (used <= 0).any():
            raise ValueError(
                f"Balance {balance.name!r}: peaks must be finite and strictly positive."
            )
        numerator = compositions[list(balance.numerator_peaks)].sum(axis=1)
        denominator = compositions[list(balance.denominator_peaks)].sum(axis=1)
        columns.append(
            (np.log(numerator / denominator) / np.log(log_base)).rename(
                f"{balance.name}{suffix}"
            )
        )
    return pd.concat(columns, axis=1)


def node_balance_frame(
    compositions: pd.DataFrame,
    balance: TraitBalance,
    *,
    log_base: float = 2.0,
) -> pd.DataFrame:
    """One column per node (matched pair) of ``balance``, named ``<balance>__node<i>``.

    For a matched balance the pooled value is the sum of these columns
    divided by the square root of their number.
    """
    return pd.concat(
        [
            TraitBalance(
                f"{balance.name}__node{position}",
                balance.family,
                balance.label,
                balance.description,
                (node,),
            ).values(compositions, log_base=log_base)
            for position, node in enumerate(balance.nodes, start=1)
        ],
        axis=1,
    )


def heterogeneity_contrast_frame(
    compositions: pd.DataFrame,
    balance: TraitBalance,
    *,
    log_base: float = 2.0,
) -> pd.DataFrame:
    """Orthonormal contrasts among a balance's nodes, orthogonal to the pooled balance.

    With ``k`` nodes there are ``k - 1`` columns, named
    ``<balance>__contrast<i>``. Together with the pooled balance they span
    exactly the nodes' log-ratios, so a disease effect on these columns is a
    disease effect that differs between strata and that the pooled balance
    cannot show.

    Raises
    ------
    ValueError
        If the balance has a single node.
    """
    if len(balance.nodes) < 2:
        raise ValueError(
            f"Balance {balance.name!r} has one node, so it has no between-node contrasts."
        )
    nodes = node_balance_frame(compositions, balance, log_base=log_base).to_numpy()
    contrasts = nodes @ helmert(nodes.shape[1], full=False).T
    return pd.DataFrame(
        contrasts,
        index=compositions.index,
        columns=[
            f"{balance.name}__contrast{i}" for i in range(1, contrasts.shape[1] + 1)
        ],
    )


def _aggregated_balance_values(
    compositions: pd.DataFrame,
    balance: TraitBalance,
    aggregate,
    log_base: float,
) -> pd.Series:
    """Balance values with each node group summarized by ``aggregate`` on the log scale.

    Node scale constants and the pooling over nodes are those of
    :meth:`TraitBalance.values`, so an ``aggregate`` returning the mean
    log abundance reproduces the balance exactly.
    """
    missing = [peak for peak in balance.peaks if peak not in compositions]
    if missing:
        raise KeyError(
            f"Balance {balance.name!r} needs peaks absent from the data: {missing}."
        )
    used = compositions[list(balance.peaks)].to_numpy(dtype=float)
    if not np.isfinite(used).all() or (used <= 0).any():
        raise ValueError(
            f"Balance {balance.name!r}: peaks must be finite and strictly positive."
        )
    total = np.zeros(len(compositions))
    for numerator, denominator in balance.nodes:
        r, s = len(numerator), len(denominator)
        scale = np.sqrt(r * s / (r + s))
        total += scale * (
            aggregate(compositions, numerator) - aggregate(compositions, denominator)
        )
    values = total / np.sqrt(len(balance.nodes)) / np.log(log_base)
    return pd.Series(values, index=compositions.index, name=balance.name)


def weighted_balance_frame(
    compositions: pd.DataFrame,
    weights: Mapping[str, float],
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
    *,
    log_base: float = 2.0,
) -> pd.DataFrame:
    """Balances whose node groups are weighted geometric means.

    Within each numerator or denominator group, each peak's log abundance is
    weighted by ``weights`` (renormalized within the group), as in Lewi's
    weighted log-ratio analysis, where the weights are usually the peaks'
    average proportions so that rare peaks count for less. Equal weights
    reproduce :func:`trait_balance_frame`. Each value is still a
    zero-sum log-contrast, so it is unaffected by closure.

    Raises
    ------
    KeyError
        If a used peak has no weight.
    ValueError
        If a weight is not positive and finite.
    """
    needed = {peak for balance in balances for peak in balance.peaks}
    absent = sorted(needed.difference(weights))
    if absent:
        raise KeyError(f"No weight for peaks: {absent}.")
    if any(not np.isfinite(weights[peak]) or weights[peak] <= 0 for peak in needed):
        raise ValueError("Weights must be positive and finite.")

    def weighted_mean_log(frame: pd.DataFrame, group: Sequence[str]) -> np.ndarray:
        w = np.array([weights[peak] for peak in group], dtype=float)
        return np.log(frame[list(group)].to_numpy(dtype=float)) @ (w / w.sum())

    return pd.concat(
        [
            _aggregated_balance_values(
                compositions, balance, weighted_mean_log, log_base
            )
            for balance in balances
        ],
        axis=1,
    )


def amalgamated_balance_frame(
    compositions: pd.DataFrame,
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
    *,
    log_base: float = 2.0,
) -> pd.DataFrame:
    """Balances whose node groups are summed (amalgamated) instead of geometrically averaged.

    Each node becomes a summed log-ratio: the log of the numerator peaks'
    total over the denominator peaks' total, less the constant log of their
    peak counts (Aitchison's amalgamation, as
    advocated by Greenacre et al., 2023). Sums are dominated by abundant
    peaks, so rare peaks count for little. A node with one peak on each side
    is unchanged. Unlike a geometric-mean balance, an amalgamation is not a
    log-contrast of the peaks, but it is still unaffected by closure.
    """

    def log_sum(frame: pd.DataFrame, group: Sequence[str]) -> np.ndarray:
        r = len(group)
        # Subtract log(r) so that a group's summary is the log of its arithmetic mean:
        # this keeps the node on the scale of the geometric-mean node it replaces.
        return np.log(frame[list(group)].to_numpy(dtype=float).sum(axis=1)) - np.log(r)

    return pd.concat(
        [
            _aggregated_balance_values(compositions, balance, log_sum, log_base)
            for balance in balances
        ],
        axis=1,
    )


def trait_balance_inner_products(
    balances: Sequence[TraitBalance] = TRAIT_BALANCES,
) -> pd.DataFrame:
    """Return the Aitchison inner products between balance directions.

    Zero off the diagonal means two directions are orthogonal in the simplex
    geometry; it says nothing about whether their values are correlated in a
    sample.
    """
    columns = list(PEAK_COLUMNS.values())
    vectors = np.column_stack([balance.vector(columns) for balance in balances])
    names = [balance.name for balance in balances]
    return pd.DataFrame(vectors.T @ vectors, index=names, columns=names)
