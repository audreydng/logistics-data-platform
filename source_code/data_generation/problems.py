"""Logic inject data challenges — tách riêng để unit test cô lập."""
from __future__ import annotations
import numpy as np
import pandas as pd


def inject_skew_choice(rng, n, primary, others, primary_ratio):
    rest_p = (1.0 - primary_ratio) / len(others)
    return rng.choice([primary] + others, size=n,
                      p=[primary_ratio] + [rest_p] * len(others))


def apply_schema_evolution(df, ts_col, change_date, cols_to_null):
    df = df.copy()
    cutoff = pd.Timestamp(change_date)
    old_mask = pd.to_datetime(df[ts_col]) < cutoff
    for col in cols_to_null:
        if col in df.columns:
            df.loc[old_mask, col] = None
    return df


def inject_duplicates(df, rng, dup_rate):
    n_dup = int(len(df) * dup_rate)
    if n_dup == 0:
        return df
    dup_idx = rng.choice(df.index, size=n_dup, replace=False)
    dups = df.loc[dup_idx].copy()
    out = pd.concat([df, dups], ignore_index=True)
    return out.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000))).reset_index(drop=True)


def inject_late_arrivals(event_ts, rng, late_rate, delay_min, delay_max):
    created = event_ts.copy()
    n = len(event_ts)
    late_mask = rng.random(n) < late_rate
    delays = rng.integers(delay_min, delay_max + 1, size=n)
    created.loc[late_mask] = event_ts.loc[late_mask] + pd.to_timedelta(delays[late_mask], unit="m")
    return created
