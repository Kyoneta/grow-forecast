import numpy as np
import pandas as pd

from src.evaluation.promotion import (
    CandidateMetrics,
    PromotionThresholds,
    compute_winkler_scores,
    evaluate_promotion_gate,
)
from src.evaluation.walk_forward import run_walk_forward
from src.features.build_features import FEATURE_COLUMNS, build_features
from src.models.forecasters import build_hgb_challenger, build_huber_challenger


def _make_daily_series(n_days: int = 110) -> pd.DataFrame:
    """Create a deterministic synthetic daily price series for challenger tests."""
    rng = np.random.default_rng(17)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    returns = rng.normal(0.0, 0.025, size=n_days)
    prices = 100000.0 * np.exp(np.cumsum(returns))
    return pd.DataFrame(
        {
            "date": dates,
            "price": prices,
            "spread_pct_mean": np.full(n_days, 0.045),
            "intraday_range": np.abs(returns) * 0.5,
            "quote_count": np.full(n_days, 4),
            "buy_paused_ratio": np.zeros(n_days),
        }
    )


def test_challenger_factories_strict_walk_forward_causality() -> None:
    """Verify Huber and shallow HGB challengers obey strict purged causality."""
    base_df = _make_daily_series(n_days=110)
    shock_date = pd.Timestamp("2025-03-25")

    shocked_df = base_df.copy()
    shocked_df.loc[shocked_df["date"] >= shock_date, "price"] *= 6.0

    for factory in (
        lambda: build_huber_challenger(alpha=100.0),
        lambda: build_hgb_challenger(loss="absolute_error", max_iter=15, min_samples_leaf=10),
    ):
        oos_base = run_walk_forward(
            build_features(base_df),
            FEATURE_COLUMNS,
            factory,
            min_train_size=40,
            refit_every=7,
            horizon=3,
        )
        oos_shocked = run_walk_forward(
            build_features(shocked_df),
            FEATURE_COLUMNS,
            factory,
            min_train_size=40,
            refit_every=7,
            horizon=3,
        )
        pre_mask = oos_base["origin_date"] < shock_date
        assert pre_mask.any()
        np.testing.assert_allclose(
            oos_base.loc[pre_mask, "pred_log_return"].to_numpy(),
            oos_shocked.loc[pre_mask, "pred_log_return"].to_numpy(),
            rtol=1e-12,
            atol=1e-12,
        )


def test_promotion_gate_approves_valid_challenger() -> None:
    """Verify gate promotes a challenger passing all accuracy, coverage, and DM checks."""
    champion = CandidateMetrics(
        model_name="compact_ridge_v1",
        ret_mae=0.0603,
        ret_rmse=0.0883,
        winkler_score=0.3341,
        coverage_pct=79.8,
        indep_pvalue_vs_naive=0.0019,
        dm_pvalue_mae_vs_champion=1.0,
        dm_pvalue_winkler_vs_champion=1.0,
    )
    challenger = CandidateMetrics(
        model_name="huber_robust",
        ret_mae=0.0595,
        ret_rmse=0.0866,
        winkler_score=0.3252,
        coverage_pct=79.8,
        indep_pvalue_vs_naive=0.0115,
        dm_pvalue_mae_vs_champion=0.2698,
        dm_pvalue_winkler_vs_champion=0.0180,
    )

    decision = evaluate_promotion_gate(champion, challenger, PromotionThresholds())
    assert decision.promoted is True
    assert decision.failed_reasons == []


def test_promotion_gate_rejects_miscalibrated_or_worse_challenger() -> None:
    """Verify gate rejects challengers failing coverage corridor or significance rules."""
    champion = CandidateMetrics(
        model_name="compact_ridge_v1",
        ret_mae=0.0603,
        ret_rmse=0.0883,
        winkler_score=0.3341,
        coverage_pct=79.8,
        indep_pvalue_vs_naive=0.0019,
        dm_pvalue_mae_vs_champion=1.0,
        dm_pvalue_winkler_vs_champion=1.0,
    )

    # Fails coverage corridor despite better point MAE and Winkler
    bad_cov = CandidateMetrics(
        model_name="overconfident_model",
        ret_mae=0.0550,
        ret_rmse=0.0800,
        winkler_score=0.3100,
        coverage_pct=71.0,
        indep_pvalue_vs_naive=0.0010,
        dm_pvalue_mae_vs_champion=0.0100,
        dm_pvalue_winkler_vs_champion=0.0100,
    )
    dec_cov = evaluate_promotion_gate(champion, bad_cov)
    assert dec_cov.promoted is False
    assert dec_cov.checks["coverage_within_corridor"] is False

    # Fails MAE, Winkler, and significance vs champion
    worse_tree = CandidateMetrics(
        model_name="hgb_l1_shallow",
        ret_mae=0.0623,
        ret_rmse=0.0901,
        winkler_score=0.3390,
        coverage_pct=79.3,
        indep_pvalue_vs_naive=0.1216,
        dm_pvalue_mae_vs_champion=0.0020,
        dm_pvalue_winkler_vs_champion=0.2500,
    )
    dec_tree = evaluate_promotion_gate(champion, worse_tree)
    assert dec_tree.promoted is False
    assert dec_tree.checks["mae_lower_than_champion"] is False
    assert dec_tree.checks["beats_naive_significantly"] is False


def test_compute_winkler_scores_penalizes_misses() -> None:
    """Verify per-row Winkler scores penalize observations outside bounds."""
    y_true = np.array([0.0, 0.05])
    lower = np.array([-0.02, -0.02])
    upper = np.array([0.02, 0.02])
    scores = compute_winkler_scores(y_true, lower, upper, alpha=0.20)
    # Row 0 inside: width = 0.04. Row 1 outside by 0.03: 0.04 + 10 * 0.03 = 0.34.
    np.testing.assert_allclose(scores, np.array([0.04, 0.34]))