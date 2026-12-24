from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUTPUT_PATH = Path("data/sample/bgl_prices_sample.csv")


def generate_synthetic_intraday_bgl(
    n_calendar_days: int = 420,
    start_date: str = "2025-06-01",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic synthetic intraday BGL quote dataset for demos and CI.

    Replicates key structural properties of the real market without redistributing
    private scraped logs: regime shifts, monthly payday seasonality, missing
    calendar days, occasional one-sided buy-paused quotes, and dirty rows.
    """
    rng = np.random.default_rng(seed)
    all_dates = pd.date_range(start_date, periods=n_calendar_days, freq="D")

    active_mask = rng.random(n_calendar_days) > 0.14
    active_mask[:20] = True
    active_mask[-10:] = True
    active_dates = all_dates[active_mask]

    rows: list[dict[str, object]] = []
    price = 180000.0
    prev_spread_pct = 0.045

    for idx, day in enumerate(active_dates):
        progress = idx / max(len(active_dates) - 1, 1)
        drift = -0.0022 if progress < 0.55 else 0.0028
        dom_angle = 2.0 * np.pi * (day.day - 1) / day.days_in_month
        payday_effect = 0.0045 * np.cos(dom_angle)
        spread_pressure = -0.18 * (prev_spread_pct - 0.045)

        daily_vol = 0.022 if progress < 0.45 else 0.040
        shock = rng.normal(0.0, daily_vol)
        if rng.random() < 0.04:
            shock += rng.choice([-1.0, 1.0]) * rng.uniform(0.08, 0.16)

        day_ret = drift + payday_effect + spread_pressure + shock
        price = float(np.clip(price * np.exp(day_ret), 12000.0, 600000.0))

        n_quotes = int(rng.integers(2, 6))
        hours = sorted(rng.choice(range(7, 23), size=n_quotes, replace=False))
        spread_pct = float(
            np.clip(0.035 + abs(day_ret) * 0.45 + rng.normal(0, 0.008), 0.02, 0.14)
        )
        prev_spread_pct = spread_pct

        for q_idx, hour in enumerate(hours):
            minute = int(rng.integers(0, 60))
            ts = day + pd.Timedelta(hours=int(hour), minutes=minute)
            intraday_jitter = rng.normal(0.0, 0.007) if q_idx < n_quotes - 1 else 0.0
            tick_mid = round(price * np.exp(intraday_jitter), -2)
            half_spread = round(tick_mid * spread_pct * 0.5, -2)

            buy_val: float | None = max(1000.0, tick_mid - half_spread)
            sell_val: float | None = tick_mid + half_spread

            draw = rng.random()
            if draw < 0.06:
                buy_val = None
            elif draw < 0.08:
                sell_val = None

            spread_val = (
                (sell_val - buy_val)
                if (buy_val is not None and sell_val is not None)
                else np.nan
            )
            is_clean = 0 if rng.random() < 0.02 else 1

            rows.append(
                {
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "buy_bgl": buy_val if buy_val is not None else np.nan,
                    "sell_bgl": sell_val if sell_val is not None else np.nan,
                    "spread": spread_val,
                    "is_clean": is_clean,
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    """Generate and save the deterministic synthetic sample dataset."""
    df = generate_synthetic_intraday_bgl()
    DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DEFAULT_OUTPUT_PATH, index=False)
    print(f"Saved {len(df)} synthetic intraday rows to {DEFAULT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()