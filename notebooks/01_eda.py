# %% [markdown]
# # 01 - Exploratory data analysis
#
# Each section answers one question that changes a modeling decision:
#
# 1. Can I trust the data?              -> cleaning
# 2. How rare is fraud?                 -> metric
# 3. Is fraud stable over time?         -> validation split
# 4. How fast do fraudsters buy?        -> rule baseline
# 5. Do shared devices/IPs signal fraud? -> features
# 6. Do the other columns help?         -> what to keep, what to skip
#
# Run it cell by cell in VS Code, or all at once: `python notebooks/01_eda.py`

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score

# Find the project folder whether this runs as a script or cell by cell
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data").is_dir())
FIG_DIR = ROOT / "images"

MIN_GROUP = 500  # ignore fraud rates for groups smaller than this

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#52514e"
plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#c3c2b7",
    "axes.titlelocation": "left",
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def fraud_rate_by(data, key):
    """Row count, fraud count and fraud rate (%) for each value of `key`."""
    out = data.groupby(key)["class"].agg(rows="size", frauds="sum", fraud_pct="mean")
    out["fraud_pct"] = (out["fraud_pct"] * 100).round(2)
    return out


def wilson_range(frauds, rows, z=1.96):
    """95% range for a fraud rate, in %. Unlike rate +/- margin, it copes with few frauds."""
    rate = frauds / rows
    center = (rate + z**2 / (2 * rows)) / (1 + z**2 / rows)
    half_width = z * np.sqrt(rate * (1 - rate) / rows + z**2 / (4 * rows**2)) / (1 + z**2 / rows)
    return 100 * (center - half_width), 100 * (center + half_width)


# %% [markdown]
# ## 1. Can I trust the data?

# %%
df = pd.read_csv(ROOT / "data/imbalancedFraudDF.csv", parse_dates=["signup_time", "purchase_time"])
ip_ranges = pd.read_csv(ROOT / "data/IpAddress_to_Country.csv").sort_values("lower_bound_ip_address")

print("Rows, columns:       ", df.shape)
print("Missing values:      ", df.isna().sum().sum())
print("Duplicate rows:      ", df.duplicated().sum())
print("One row per user:    ", df["user_id"].is_unique)
print("Purchase before signup:", (df["purchase_time"] < df["signup_time"]).sum())
print("Signups:  ", df["signup_time"].min(), "to", df["signup_time"].max())
print("Purchases:", df["purchase_time"].min(), "to", df["purchase_time"].max())
print(df[["purchase_value", "age"]].describe().round(1))

# %%
# How long after signup do people buy?
MINUTE, HOUR, DAY = 60, 3600, 86400
df["seconds_to_purchase"] = (df["purchase_time"] - df["signup_time"]).dt.total_seconds()
print(pd.cut(df["seconds_to_purchase"],
             bins=[0, 1, MINUTE, HOUR, DAY, 7 * DAY, 30 * DAY, np.inf],
             labels=["1 second or less", "up to 1 minute", "up to 1 hour", "up to 1 day",
                     "up to 7 days", "up to 30 days", "over 30 days"],
             include_lowest=True).value_counts(sort=False))
print("Shortest times over 1 second:",
      df.loc[df["seconds_to_purchase"] > 1, "seconds_to_purchase"].nsmallest(5).tolist())

# %%
# 739 purchases came exactly 1 second after signup, and the next fastest took 137 seconds.
# Any cutoff in that gap selects the same rows. One minute is easy to explain, and
# signing up and paying that quickly suggests a script rather than a person.
FAST_SECONDS = 60
df["is_fast"] = df["seconds_to_purchase"] <= FAST_SECONDS

# %%
# Look up countries: find the last range starting at or below each IP,
# then check that the IP is also below the end of that range.
pos = np.searchsorted(ip_ranges["lower_bound_ip_address"], df["ip_address"], side="right") - 1
in_range = (pos >= 0) & (df["ip_address"].to_numpy() <= ip_ranges["upper_bound_ip_address"].to_numpy()[pos])
df["country"] = np.where(in_range, ip_ranges["country"].to_numpy()[pos], "Unknown")
print(f"IPs with no matching country: {(df['country'] == 'Unknown').mean():.1%}")

# %% [markdown]
# ## 2. How rare is fraud?

# %%
print(f"{df['class'].sum():,} frauds in {len(df):,} transactions ({df['class'].mean():.2%})")

# %% [markdown]
# ## 3. Is fraud stable over time?

# %%
df["month"] = df["purchase_time"].dt.to_period("M")

monthly = fraud_rate_by(df, "month")
monthly["fraud_pct_without_fast"] = fraud_rate_by(df[~df["is_fast"]], "month")["fraud_pct"]
print(monthly)

# %%
# 95% range for each monthly rate. Months with fewer transactions get a wider range.
slow_monthly = fraud_rate_by(df[~df["is_fast"]], "month")
rate = slow_monthly["frauds"] / slow_monthly["rows"]
low, high = wilson_range(slow_monthly["frauds"], slow_monthly["rows"])
print(pd.DataFrame({"fraud_pct": 100 * rate, "low": low, "high": high}).round(2))

# %%
labels = monthly.index.strftime("%b")
fig, (ax_rate, ax_zoom, ax_rows) = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
ax_rate.plot(labels, monthly["fraud_pct"], color=ORANGE, lw=2, marker="o", label="All purchases")
ax_rate.plot(labels, monthly["fraud_pct_without_fast"], color=BLUE, lw=2, marker="o",
             label=f"Without purchases within {FAST_SECONDS}s of signup")
ax_rate.annotate(f"{monthly['fraud_pct'].iloc[0]:.0f}%", (0, monthly["fraud_pct"].iloc[0]),
                 xytext=(8, -4), textcoords="offset points", color=GRAY)
ax_rate.set(title="Fraud rate by purchase month, 2015 (%)", ylim=(0, None))
ax_rate.legend(frameon=False)
ax_zoom.errorbar(labels, 100 * rate, yerr=[100 * rate - low, high - 100 * rate],
                 color=BLUE, lw=2, marker="o", elinewidth=1, capsize=3)
ax_zoom.set(title=f"Zoomed in: without purchases within {FAST_SECONDS}s of signup (%, with 95% range)",
            ylim=(0, None))
ax_rows.bar(labels, monthly["rows"], color=BLUE, width=0.6)
ax_rows.set_title("Transactions by purchase month, 2015")
fig.tight_layout()
fig.savefig(FIG_DIR / "eda_fraud_by_month.png")
plt.show()

# %% [markdown]
# ### Choose the cutoff date
#
# Sections 1-3 use all rows, but only to check dates, volumes and fraud counts.
# Sections 4-6 relate features to fraud, so they only use purchases before `EDA_END`.
# Later purchases are kept for validation.
#
# Why May 1:
# - Signups stop on August 18, so later purchases come only from older accounts.
#   That makes mid-August the latest sensible end for testing.
# - It leaves three full months for testing (May, June, July), with 90+ frauds in each.
# - It keeps 919 frauds for exploration, but only 180 are outside the January attack.
#   June 1 would also work: 93 more frauds to learn from, but one less month for testing.

# %%
EDA_END = "2015-05-01"

for name, part in [("Before cutoff", df[df["purchase_time"] < EDA_END]),
                   ("From cutoff on", df[df["purchase_time"] >= EDA_END])]:
    print(f"{name}: {len(part):,} rows, {part['class'].sum():,} frauds")

# Only split out fast purchases before the cutoff. How a feature relates to fraud
# in the later period should stay unseen.
before = df[df["purchase_time"] < EDA_END]
print(f"Frauds before cutoff, without fast purchases: {before.loc[~before['is_fast'], 'class'].sum():,}")

# %% [markdown]
# ## 4. How fast do fraudsters buy?

# %%
# Count earlier purchases on the same device or IP. Counting only the past matters:
# a total over the whole dataset would include purchases that had not happened yet.
df = df.sort_values("purchase_time", kind="stable").reset_index(drop=True)
df["device_prior"] = df.groupby("device_id").cumcount()
df["ip_prior"] = df.groupby("ip_address").cumcount()
df["country_prior"] = df.groupby("country").cumcount()

eda = df[df["purchase_time"] < EDA_END].copy()
print(f"EDA rows: {len(eda):,}, frauds: {eda['class'].sum():,}")

print(fraud_rate_by(eda, "is_fast"))
fast = eda[eda["is_fast"]]
print("Fast purchases:", fast["purchase_time"].min(), "to", fast["purchase_time"].max())
print("Seconds to purchase among them:", sorted(fast["seconds_to_purchase"].unique().tolist()))

# %% [markdown]
# ## 5. Do shared devices and IPs signal fraud?
#
# Fast purchases are left out, so this shows what remains after a simple rule.

# %%
slow = eda[~eda["is_fast"]].copy()
for col in ["device_prior", "ip_prior"]:
    print(fraud_rate_by(slow, slow[col].clip(upper=2)), "\n")

# %%
# Are these differences more than chance? Fisher's exact test works with few frauds.
# Repeats on a device or IP used in the January attack could just be leftovers of it,
# so the last comparison leaves those out.
def compare(name, a, b):
    """Print fraud rates for two groups, and the p-value for their difference."""
    if a.empty or b.empty:
        print(f"{name}: no rows to compare")
        return
    counts = [[g["class"].sum(), (g["class"] == 0).sum()] for g in (a, b)]
    print(f"{name}: {a['class'].mean():.2%} ({a['class'].sum()} of {len(a):,}) vs "
          f"{b['class'].mean():.2%} ({b['class'].sum()} of {len(b):,}), "
          f"p = {fisher_exact(counts).pvalue:.2g}")


for label, id_col, col in [("Device", "device_id", "device_prior"), ("IP", "ip_address", "ip_prior")]:
    first, repeat = slow[slow[col] == 0], slow[slow[col] >= 1]
    in_attack = repeat[id_col].isin(fast[id_col])
    compare(f"{label}, 1+ earlier purchases vs none", repeat, first)
    compare(f"{label}, 1 vs 2+", repeat[repeat[col] == 1], repeat[repeat[col] >= 2])
    compare(f"{label}, 1+ vs none, without attack {label}s", repeat[~in_attack], first)

# %% [markdown]
# **Takeaways (purchases before May 1, without fast purchases)**
# - Device: keep it, starting with a yes/no feature, "has this device been used before?"
#   Repeat devices have about 5x the fraud rate, and the attack does not explain it.
#   There is no evidence that the number of earlier purchases adds more.
# - Device covers only 16 of the 180 frauds, so it cannot catch most fraud on its own.
# - IP: weak case. Every repeat IP was used in the January attack.

# %%
# Running counts can also grow just because time passes. Compare the monthly averages:
# a feature that keeps climbing takes values in the future that the model never saw.
print(df.groupby("month")[["device_prior", "ip_prior", "country_prior"]].mean().round(2))

# Feature suggestion: country_prior climbs from about 270 to 25,900, so do not use it as is.
# Use the country's share of all purchases in the last 30 days instead:
#   purchases from this country in the last 30 days / all purchases in the last 30 days
# The 30-day window stops it growing with time, and the share stops it growing with the business.
# Count only purchases made before the one being scored. Early January shares will be noisy,
# because there are few earlier purchases to count.
# Low priority: section 6 finds no clear fraud differences between countries.

# %% [markdown]
# ## 6. Do the other columns help?

# %%
# Group hours into 6-hour blocks, so a peak at any time of day can show up.
for event in ["signup", "purchase"]:
    slow[f"{event}_hour"] = slow[f"{event}_time"].dt.hour
    slow[f"{event}_block"] = pd.cut(slow[f"{event}_hour"], bins=[0, 6, 12, 18, 24], right=False,
                                    labels=["00-05h", "06-11h", "12-17h", "18-23h"]).astype(str)

# For each group: its fraud rate, a 95% range, and a test against all other rows.
# Testing many groups makes a few low p-values likely by chance, so the bar is
# 0.05 divided by the number of groups tested (Bonferroni correction).
for col in ["source", "browser", "sex", "country", "signup_block", "purchase_block"]:
    table = fraud_rate_by(slow, col)
    table = table[table["rows"] >= MIN_GROUP].copy()
    low, high = wilson_range(table["frauds"], table["rows"])
    table["low"], table["high"] = low.round(2), high.round(2)

    p_values = []
    for frauds, rows in zip(table["frauds"], table["rows"]):
        other_frauds, other_rows = slow["class"].sum() - frauds, len(slow) - rows
        p_values.append(fisher_exact([[frauds, rows - frauds],
                                      [other_frauds, other_rows - other_frauds]]).pvalue)
    table["p_vs_others"] = np.round(p_values, 3)

    print(table.sort_values("fraud_pct", ascending=False))
    print(f"Significant if p is below {0.05 / len(table):.3f}\n")

# %%
# How well does each number separate fraud on its own?
#
# ROC AUC: pick one fraud and one normal purchase at random. How often does the fraud
# have the higher value? 0.5 = no separation, near 1 = frauds are higher, near 0 = frauds
# are lower. Judge the distance from 0.5 in either direction.
#
# This is a quick screen, not a reason to drop a column:
# - With only 180 frauds, chance alone can move a typical AUC by about 0.04.
# - It misses rare but strong signals. device_prior scores low because about 98% of
#   purchases are on new devices, yet repeat devices have 5x the fraud rate (section 5).
# - It misses patterns that are not simply "higher" or "lower", such as a peak at certain
#   hours. The 6-hour blocks above cover that.
numeric = ["purchase_value", "age", "seconds_to_purchase", "purchase_hour", "signup_hour",
           "device_prior", "ip_prior"]
auc = pd.Series({col: roc_auc_score(slow["class"], slow[col]) for col in numeric})
print(auc.round(3))
