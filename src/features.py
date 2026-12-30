"""Build features for the fraud model.

The evidence for each choice is in notebooks/01_eda.py. Every feature uses only the purchase
itself and purchases made strictly before it, as a live system would.

Usage:
    from features import MODEL_FEATURES, load_features
    df = load_features()

Quick check: python src/features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

FAST_SECONDS = 60  # EDA section 1: 739 purchases took 1 second, the next fastest took 137
COUNTRY_WINDOW = pd.Timedelta(days=30)

# `is_fast` is not listed: a rule handles those purchases, and the model trains on the rest.
# Left out on purpose: IP counts (weak evidence) and calendar dates (they never repeat).
NUMERIC_FEATURES = [
    "purchase_value",
    "age",
    "seconds_to_purchase",
    "signup_hour",
    "purchase_hour",
    "device_used_before",
    "country_share_30d",
]
# Kept as text. Encode them in the training pipeline, fitted on training data only.
CATEGORICAL_FEATURES = ["source", "browser", "sex"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def add_country(df, ip_ranges):
    """Add `country` by finding the IP range that contains each address."""
    ip_ranges = ip_ranges.sort_values("lower_bound_ip_address")
    starts = ip_ranges["lower_bound_ip_address"].to_numpy()
    ends = ip_ranges["upper_bound_ip_address"].to_numpy()
    ips = df["ip_address"].to_numpy()

    # Last range starting at or below each IP, if the IP is also below that range's end
    pos = np.searchsorted(starts, ips, side="right") - 1
    in_range = (pos >= 0) & (ips <= ends[pos])
    return df.assign(country=np.where(in_range, ip_ranges["country"].to_numpy()[pos], "Unknown"))


def count_recent(times, window):
    """For each time, count the earlier times within `window`. `times` must be sorted."""
    times = times.to_numpy()
    first_in_window = np.searchsorted(times, times - window.to_timedelta64(), side="left")
    first_at_same_time = np.searchsorted(times, times, side="left")
    return first_at_same_time - first_in_window


def build_features(df, ip_ranges):
    """Return purchases sorted by time, with all feature columns added."""
    df = add_country(df, ip_ranges)
    df = df.sort_values("purchase_time", kind="stable").reset_index(drop=True)

    # Time since signup, and the speed rule
    df["seconds_to_purchase"] = (df["purchase_time"] - df["signup_time"]).dt.total_seconds()
    df["is_fast"] = df["seconds_to_purchase"] <= FAST_SECONDS

    # Hour of day repeats, so later months hold no unseen values
    df["signup_hour"] = df["signup_time"].dt.hour
    df["purchase_hour"] = df["purchase_time"].dt.hour

    # Was there an earlier purchase on this device? (1 = yes)
    first_on_device = df.groupby("device_id")["purchase_time"].transform("min")
    df["device_used_before"] = (first_on_device < df["purchase_time"]).astype(int)

    # Country's share of purchases in the last 30 days. Noisy in early January, when there
    # is little history. If there is none at all, the share is 0.
    from_country = df.groupby("country")["purchase_time"].transform(count_recent, window=COUNTRY_WINDOW)
    from_anywhere = count_recent(df["purchase_time"], COUNTRY_WINDOW)
    df["country_share_30d"] = from_country.astype(int) / np.maximum(from_anywhere, 1)

    return df


def load_features(data_dir=DATA_DIR):
    """Read the raw files and return the purchases with features."""
    df = pd.read_csv(data_dir / "imbalancedFraudDF.csv", parse_dates=["signup_time", "purchase_time"])
    ip_ranges = pd.read_csv(data_dir / "IpAddress_to_Country.csv")
    return build_features(df, ip_ranges)


if __name__ == "__main__":
    features = load_features()
    print(f"{len(features):,} purchases, {features['is_fast'].sum():,} caught by the speed rule")
    print("Missing values:", features[MODEL_FEATURES].isna().sum().sum())
    print(features[NUMERIC_FEATURES].describe().T[["mean", "min", "50%", "max"]].round(3))
    by_month = features.groupby(features["purchase_time"].dt.to_period("M"))
    print("\nMonthly averages, to check for drift:")
    print(by_month[["device_used_before", "country_share_30d"]].mean().round(3))
