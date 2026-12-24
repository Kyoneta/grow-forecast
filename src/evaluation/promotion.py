from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class PromotionThresholds:
    """Acceptance thresholds for promoting a challenger over the current champion."""

    min_coverage_pct: float = 75.0
    max_coverage_pct: float = 85.0
    max_naive_indep_pvalue: float = 0.05
    max_champion_dm_pvalue: float = 0.05
    require_mae_improvement: bool = True
    require_winkler_improvement: bool = True


@dataclass(frozen=True)
class CandidateMetrics:
    """Summary metrics required to evaluate a single challenger against the champion."""

    model_name: str
    ret_mae: float
    ret_rmse: float
    winkler_score: float
    coverage_pct: float
    indep_pvalue_vs_naive: float
    dm_pvalue_mae_vs_champion: float
    dm_pvalue_winkler_vs_champion: float


@dataclass(frozen=True)
class PromotionDecision:
    """Structured audit verdict produced by the automated promotion gate."""

    model_name: str
    promoted: bool
    checks: dict[str, bool]
    failed_reasons: list[str]

    def to_dict(self) -> dict[str, object]:
        """Serialize decision to a JSON-compatible dictionary."""
        return asdict(self)


def compute_winkler_scores(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.20,
) -> np.ndarray:
    """Compute per-observation Winkler interval scores on valid conformal rows."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("Miscoverage level 'alpha' must lie strictly between 0 and 1.")

    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    valid = ~(np.isnan(lo) | np.isnan(hi))
    if not np.any(valid):
        raise ValueError("No valid conformal intervals available for Winkler scoring.")

    yt_v = yt[valid]
    lo_v = lo[valid]
    hi_v = hi[valid]
    return (
        (hi_v - lo_v)
        + (2.0 / alpha) * np.maximum(0.0, lo_v - yt_v)
        + (2.0 / alpha) * np.maximum(0.0, yt_v - hi_v)
    )


def evaluate_promotion_gate(
    champion: CandidateMetrics,
    challenger: CandidateMetrics,
    thresholds: PromotionThresholds | None = None,
) -> PromotionDecision:
    """Decide whether a challenger model may replace the production champion.

    A challenger is promoted only if it simultaneously:
    1. Beats Naive Persistence significantly on non-overlapping independent blocks.
    2. Keeps empirical conformal coverage within the configured safety corridor.
    3. Strictly improves MAE and Winkler score relative to the champion.
    4. Achieves statistically significant HAC Diebold-Mariano improvement over
       the champion on either MAE or Winkler score.
    """
    cfg = thresholds or PromotionThresholds()

    beats_naive_sig = challenger.indep_pvalue_vs_naive < cfg.max_naive_indep_pvalue
    coverage_in_band = (
        cfg.min_coverage_pct <= challenger.coverage_pct <= cfg.max_coverage_pct
    )
    mae_improved = (
        (challenger.ret_mae < champion.ret_mae)
        if cfg.require_mae_improvement
        else True
    )
    winkler_improved = (
        (challenger.winkler_score < champion.winkler_score)
        if cfg.require_winkler_improvement
        else True
    )
    sig_vs_champion = (
        (
            challenger.ret_mae < champion.ret_mae
            and challenger.dm_pvalue_mae_vs_champion < cfg.max_champion_dm_pvalue
        )
        or (
            challenger.winkler_score < champion.winkler_score
            and challenger.dm_pvalue_winkler_vs_champion < cfg.max_champion_dm_pvalue
        )
    )

    checks = {
        "beats_naive_significantly": beats_naive_sig,
        "coverage_within_corridor": coverage_in_band,
        "mae_lower_than_champion": mae_improved,
        "winkler_lower_than_champion": winkler_improved,
        "significant_gain_vs_champion": sig_vs_champion,
    }

    reasons: list[str] = []
    if not beats_naive_sig:
        reasons.append(
            f"Independent-block p-value vs Naive ({challenger.indep_pvalue_vs_naive:.4f}) "
            f">= {cfg.max_naive_indep_pvalue}"
        )
    if not coverage_in_band:
        reasons.append(
            f"Conformal coverage ({challenger.coverage_pct:.2f}%) outside "
            f"[{cfg.min_coverage_pct:.1f}%, {cfg.max_coverage_pct:.1f}%]"
        )
    if not mae_improved:
        reasons.append(
            f"MAE ({challenger.ret_mae:.5f}) did not beat champion ({champion.ret_mae:.5f})"
        )
    if not winkler_improved:
        reasons.append(
            f"Winkler ({challenger.winkler_score:.5f}) did not beat champion "
            f"({champion.winkler_score:.5f})"
        )
    if not sig_vs_champion:
        reasons.append(
            f"No statistically significant DM gain vs champion "
            f"(MAE p={challenger.dm_pvalue_mae_vs_champion:.4f}, "
            f"Winkler p={challenger.dm_pvalue_winkler_vs_champion:.4f})"
        )

    return PromotionDecision(
        model_name=challenger.model_name,
        promoted=all(checks.values()),
        checks=checks,
        failed_reasons=reasons,
    )