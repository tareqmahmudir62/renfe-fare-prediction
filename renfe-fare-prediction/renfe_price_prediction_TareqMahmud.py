"""
Renfe ticket price prediction
Emerging Tech & AI case study, HTW Berlin, second semester
Tareq Mahmud, 2026

Can we predict what a Renfe high-speed train ticket will cost from what is known at search time
(route, train, class, fare, departure day and hour, how many days before departure)?
And how good is the prediction on later months the model hasn't seen?

Data: renfe.csv from Zenodo, doi:10.5281/zenodo.18466145 (CC BY 4.0), see data/README.md.
The Zenodo page says 2.4M rows, Madrid-Barcelona only, full year 2019. The file actually has
7.67M rows, 8 routes and departures from 12 Apr to 20 Oct 2019, so everything here goes by the file.

Run from the repo root:   python renfe_price_prediction.py
Takes about 10-20 min. Charts are saved to charts/, all numbers to out/results.json.
"""

import json, time, warnings
import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb

warnings.filterwarnings("ignore")
SEED = 42
SAMPLE_SIZE = 1_000_000      # sample size for the models (full data is too slow)
KNN_REFERENCE = 200_000      # KNN keeps all its training rows, so predicting gets slow with more
Path("charts").mkdir(exist_ok=True); Path("out").mkdir(exist_ok=True)
RESULTS = {}                 # all numbers end up in out/results.json

# same chart style everywhere (also used in the slides)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.figsize": (10, 5.4), "figure.dpi": 110, "savefig.dpi": 200,
    "font.size": 12, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": INK2, "axes.edgecolor": "#bbbbbb", "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "legend.frameon": False, "text.color": INK,
})
def save(fig, name):
    fig.tight_layout(); fig.savefig(f"charts/{name}.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
euro = mtick.FuncFormatter(lambda v, _: f"€{v:,.0f}")


# ======================================================================
# 1. Load the data
# ======================================================================

t0 = time.time()
raw = pl.read_csv("data/renfe.csv", try_parse_dates=True)
print(f"Loaded {raw.height:,} rows × {raw.width} columns in {time.time()-t0:.0f}s")
print(raw.schema)
print(raw.head())

RESULTS["raw_rows"] = raw.height
RESULTS["raw_cols"] = raw.width
RESULTS["dep_min"] = str(raw["start_date"].min()); RESULTS["dep_max"] = str(raw["start_date"].max())
RESULTS["obs_min"] = str(raw["insert_date"].min()); RESULTS["obs_max"] = str(raw["insert_date"].max())
print("Departures:", RESULTS["dep_min"], "->", RESULTS["dep_max"])
print("Observed (scraped):", RESULTS["obs_min"], "->", RESULTS["obs_max"])
print(raw.describe())


# insert_date = when the price was scraped (the search date), start_date / end_date = departure /
# arrival, price = ticket price in EUR (the target).
# One row = one price quote for one train on one search day, not a sale. The same train is quoted
# again and again as departure gets closer, so the rows are NOT independent (this matters for the
# split and the confidence intervals later).
# Price is a number -> regression, not classification (so no precision/recall, no SMOTE).
# It's a forecast of the quoted price, not a causal model: it doesn't show that booking early
# *causes* a lower price.


# ======================================================================
# 2. Missing values, duplicates, impossible rows
# ======================================================================

missing = pd.DataFrame({
    "missing_rows": raw.null_count().row(0),
    "missing_%": [round(v / raw.height * 100, 2) for v in raw.null_count().row(0)],
}, index=raw.columns)
print(missing)
RESULTS["missing"] = missing["missing_rows"].to_dict()

# are the rows without class/fare the same ones without a price?
both = raw.filter(pl.col("train_class").is_null())
print("rows without class/fare:", both.height, "| of these also without price:", both["price"].null_count())
RESULTS["class_null_also_price_null"] = both["price"].null_count()

# is a missing price random? check the missing rate by lead time
lead = raw.with_columns(((pl.col("start_date") - pl.col("insert_date")).dt.total_hours() / 24).alias("lead"))
bins = [-1e9, 3, 7, 14, 30, 45, 1e9]
labels = ["0–3", "4–7", "8–14", "15–30", "31–45", "46+"]
lead_pd = lead.filter(pl.col("lead") >= 0).select("lead", pl.col("price").is_null().alias("miss")).to_pandas()
lead_pd["bucket"] = pd.cut(lead_pd["lead"], bins=bins, labels=labels)
miss_by_lead = lead_pd.groupby("bucket", observed=True)["miss"].mean() * 100
print(miss_by_lead.round(1))
RESULTS["miss_by_lead"] = miss_by_lead.round(1).to_dict()
del lead_pd

fig, ax = plt.subplots()
ax.bar(miss_by_lead.index.astype(str), miss_by_lead.values, color=BLUE, width=0.6)
for i, v in enumerate(miss_by_lead.values):
    ax.text(i, v + 0.3, f"{v:.1f}%", ha="center", color=INK)
ax.set(title="Missing price rises as departure gets closer",
       xlabel="Days between search and departure", ylabel="Rows with no price")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
save(fig, "10_missing_price_by_lead")


# missing prices are ~3x more common right before departure than 6 weeks ahead -> sold out fares,
# not random gaps. So these rows are dropped and the target is never imputed (that would invent prices).

# cleaning rules: only fixed validity checks, nothing is learned from the data here,
# so doing this before the train/test split doesn't leak anything
impact = []
df = raw
n = df.height
df = df.unique(maintain_order=True);            impact.append(("Exact duplicate rows (scraper repeats)", n - df.height)); n = df.height
df = df.filter(pl.col("price").is_not_null());  impact.append(("No price (target missing, likely sold out)", n - df.height)); n = df.height
df = df.filter(pl.col("price") > 0);            impact.append(("Price = €0 (data error)", n - df.height)); n = df.height
df = df.with_columns(((pl.col("start_date") - pl.col("insert_date")).dt.total_hours() / 24).alias("days_to_departure"))
df = df.filter(pl.col("days_to_departure") >= 0); impact.append(("Scraped after departure (negative lead time)", n - df.height)); n = df.height
impact_df = pd.DataFrame(impact, columns=["rule", "rows_removed"])
impact_df["% of raw"] = (impact_df.rows_removed / raw.height * 100).round(2)
print(impact_df.to_string(index=False))
print(f"\nRows kept: {df.height:,} ({df.height/raw.height*100:.1f}% of raw)")
print("Missing values left in any column:", sum(df.null_count().row(0)))
RESULTS["impact"] = impact_df.to_dict(orient="records"); RESULTS["clean_rows"] = df.height
RESULTS["missing_after_clean"] = int(sum(df.null_count().row(0)))
del raw, lead, both


# ======================================================================
# 3. Outliers: IQR rule vs 3-sigma rule
# ======================================================================

p = df["price"]
q1, q3 = p.quantile(0.25), p.quantile(0.75); iqr = q3 - q1
iqr_hi = q3 + 1.5 * iqr; sig_hi = p.mean() + 3 * p.std()
n_iqr = df.filter(pl.col("price") > iqr_hi).height
n_sig = df.filter(pl.col("price") > sig_hi).height
print(f"IQR upper fence  €{iqr_hi:.2f} -> {n_iqr:,} rows ({n_iqr/df.height*100:.2f}%)")
print(f"3-sigma limit     €{sig_hi:.2f} -> {n_sig:,} rows ({n_sig/df.height*100:.2f}%)")
print("(Lower fences are negative, so no low outliers.)")
flag = df.filter(pl.col("price") > iqr_hi)
by_class = flag["train_class"].value_counts().sort("count", descending=True)
by_route = flag.select((pl.col("origin") + " → " + pl.col("destination")).alias("route"))["route"].value_counts().sort("count", descending=True)
print(by_class.head(4)); print(by_route.head(3))
share_prem = flag.filter(pl.col("train_class").is_in(["Preferente", "Turista Plus"])).height / flag.height * 100
share_bcn = flag.filter((pl.col("origin").is_in(["MADRID", "BARCELONA"])) & (pl.col("destination").is_in(["MADRID", "BARCELONA"]))).height / flag.height * 100
print(f"Flagged rows in Preferente/Turista Plus: {share_prem:.1f}% | on Madrid–Barcelona: {share_bcn:.1f}%")
RESULTS["outliers"] = dict(iqr_fence=round(iqr_hi, 2), iqr_rows=n_iqr, sigma_limit=round(sig_hi, 2), sigma_rows=n_sig,
                           iqr_pct=round(n_iqr/df.height*100, 2), sigma_pct=round(n_sig/df.height*100, 2),
                           share_premium_class=round(share_prem, 1), share_mad_bcn=round(share_bcn, 1),
                           q1=q1, q3=q3, mean=round(p.mean(), 2), median=p.median(), std=round(p.std(), 2),
                           min=p.min(), max=p.max())

# box plot by class: are the high prices errors or just first class tickets?
classes = ["Turista", "Turista con enlace", "Turista Plus", "Preferente"]
box_sample = df.filter(pl.col("train_class").is_in(classes)).sample(n=300_000, seed=SEED).select("train_class", "price").to_pandas()
fig, ax = plt.subplots()
data = [box_sample.loc[box_sample.train_class == c, "price"] for c in classes]
bp = ax.boxplot(data, vert=False, widths=0.5, patch_artist=True, flierprops=dict(marker="o", markersize=2, alpha=0.25, markerfacecolor=INK2, markeredgecolor="none"),
                medianprops=dict(color=INK), boxprops=dict(facecolor="#cce3fd", edgecolor=BLUE), whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
ax.set_yticks(range(1, len(classes) + 1), classes)
ax.axvline(iqr_hi, color=ORANGE, lw=2, ls="--"); ax.text(sig_hi + 6, 2.62, f"IQR fence €{iqr_hi:.0f} (dashed)", color=INK)
ax.axvline(sig_hi, color=AQUA, lw=2, ls=":"); ax.text(sig_hi + 6, 2.32, f"3σ limit €{sig_hi:.0f} (dotted)", color=INK)
ax.xaxis.set_major_formatter(euro)
ax.set(title="High prices are first-class tickets, not errors", xlabel="Ticket price")
save(fig, "11_outliers_by_class")


# both rules flag ~0.5% of rows and almost all of them are Preferente / Turista Plus on
# Madrid-Barcelona, so they're real first class prices, not errors. Keep them and predict
# log(1 + price) instead, so a few expensive tickets don't dominate the squared error.


# ======================================================================
# 4. Feature engineering
# ======================================================================

SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
df = df.with_columns(
    (pl.col("origin") + "–" + pl.col("destination")).alias("route"),
    pl.col("start_date").dt.month().alias("month"),
    pl.col("start_date").dt.quarter().alias("quarter"),
    (pl.col("start_date").dt.weekday() - 1).alias("day_of_week"),          # 0 = Monday
    pl.col("start_date").dt.ordinal_day().alias("day_of_year"),
    (pl.col("start_date").dt.hour() + pl.col("start_date").dt.minute() / 60).alias("dep_hour"),
    ((pl.col("end_date") - pl.col("start_date")).dt.total_minutes() / 60).alias("duration_h"),
    pl.col("start_date").dt.date().alias("dep_day"),
).with_columns(
    (pl.col("day_of_week") >= 5).cast(pl.Int8).alias("is_weekend"),
    pl.col("month").replace_strict(SEASON).alias("season"),
    (2 * np.pi * pl.col("month") / 12).sin().alias("month_sin"), (2 * np.pi * pl.col("month") / 12).cos().alias("month_cos"),
    (2 * np.pi * pl.col("day_of_week") / 7).sin().alias("dow_sin"), (2 * np.pi * pl.col("day_of_week") / 7).cos().alias("dow_cos"),
)
CAT = ["route", "train_type", "train_class", "fare", "season"]
NUM = ["days_to_departure", "month", "quarter", "day_of_week", "is_weekend", "day_of_year",
       "dep_hour", "duration_h", "month_sin", "month_cos", "dow_sin", "dow_cos"]
print({c: df[c].n_unique() for c in CAT})
print(df.select(CAT + NUM).head())


# lead time (days between search and departure) is the main 'book early or late' feature.
# departure hour and trip duration come from the timetable, so they're known before travel (no leakage).
# sin/cos of month and weekday so that Dec/Jan and Sun/Mon end up close (matters for KNN + linear).
# route only has 8 values -> one-hot is fine, no need for target encoding.


# ======================================================================
# 5. Exploratory data analysis (all cleaned rows)
# ======================================================================

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [2, 1]})
prices = df["price"].sample(n=1_000_000, seed=SEED).to_numpy()
a1.hist(prices, bins=120, color=BLUE, edgecolor="white", linewidth=0.3)
a1.axvline(np.median(prices), color=ORANGE, lw=2); a1.text(np.median(prices) + 3, a1.get_ylim()[1] * 0.9, f"median €{np.median(prices):.0f}", color=ORANGE)
a1.xaxis.set_major_formatter(euro); a1.set(title="Ticket price distribution", xlabel="Price", ylabel="Rows (1M sample)")
a2.boxplot(prices, vert=True, widths=0.5, patch_artist=True, boxprops=dict(facecolor="#cce3fd", edgecolor=BLUE), medianprops=dict(color=INK),
           whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE), flierprops=dict(marker="o", markersize=2, alpha=0.2, markerfacecolor=INK2, markeredgecolor="none"))
a2.yaxis.set_major_formatter(euro); a2.set_xticks([]); a2.set(title="Box plot")
save(fig, "01_price_distribution")
skew = float(pd.Series(prices).skew()); RESULTS["skew"] = round(skew, 2); print("skewness", round(skew, 2))

weekly = (df.group_by(pl.col("start_date").dt.truncate("1w").alias("week"))
            .agg(pl.col("price").mean().alias("avg"), pl.len().alias("n")).sort("week").to_pandas())
fig, ax = plt.subplots()
weekly = weekly[weekly.n >= 5000]          # drop the near-empty first week
ax.plot(weekly.week, weekly.avg, color=BLUE, lw=2, marker="o", markersize=5)
ax.yaxis.set_major_formatter(euro); ax.set_ylim(35, weekly.avg.max() + 5)
ax.set(title="Average price by departure week, April–October 2019", ylabel="Average price", xlabel="Departure week")
save(fig, "02_price_trend_weekly")

def avg_by(col, order=None):
    t = df.group_by(col).agg(pl.col("price").mean().alias("avg"), pl.col("price").median().alias("median"), pl.len().alias("rows")).sort(col).to_pandas().set_index(col)
    return t.loc[order] if order else t
MONTHS = {4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct"}
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
by_month = avg_by("month"); by_q = avg_by("quarter"); by_season = avg_by("season", ["Spring", "Summer", "Autumn"]); by_dow = avg_by("day_of_week")
RESULTS["eda_month"] = {MONTHS[k]: dict(avg=round(v.avg, 2), rows=int(v.rows)) for k, v in by_month.iterrows()}
RESULTS["eda_quarter"] = {f"Q{k}": dict(avg=round(v.avg, 2), rows=int(v.rows)) for k, v in by_q.iterrows()}
RESULTS["eda_season"] = {k: dict(avg=round(v.avg, 2), rows=int(v.rows)) for k, v in by_season.iterrows()}
RESULTS["eda_dow"] = {DOW[k]: round(v.avg, 2) for k, v in by_dow.iterrows()}
print(by_month, by_q, by_season, by_dow, sep="\n\n")

def bar(ax, labels, vals, title, highlight=None, ylim=(0, 75)):
    cols = [ORANGE if (highlight is not None and i == highlight) else BLUE for i in range(len(vals))]
    ax.bar(labels, vals, color=cols, width=0.6)
    for i, v in enumerate(vals): ax.text(i, v + 0.8, f"€{v:.1f}", ha="center", color=INK, fontsize=11)
    ax.yaxis.set_major_formatter(euro); ax.set_ylim(*ylim); ax.set_title(title)

fig, axs = plt.subplots(2, 2, figsize=(12, 8))
bar(axs[0, 0], [MONTHS[m] for m in by_month.index], by_month.avg.values, "By departure month", int(np.argmax(by_month.avg.values)))
bar(axs[0, 1], [f"Q{q}" for q in by_q.index], by_q.avg.values, "By quarter (Q4 = October only)", int(np.argmax(by_q.avg.values)))
bar(axs[1, 0], by_season.index, by_season.avg.values, "By season (no winter in the data)", int(np.argmax(by_season.avg.values)))
bar(axs[1, 1], DOW, by_dow.avg.values, "By day of week", int(np.argmax(by_dow.avg.values)))
fig.suptitle("Average ticket price by calendar period (orange = highest)", x=0.01, ha="left", fontsize=15, fontweight="bold")
save(fig, "03_avg_price_calendar")
for name, lab, vals in [("03a_avg_by_month", [MONTHS[m] for m in by_month.index], by_month.avg.values),
                        ("03b_avg_by_quarter", [f"Q{q}" for q in by_q.index], by_q.avg.values),
                        ("03c_avg_by_season", list(by_season.index), by_season.avg.values),
                        ("03d_avg_by_dow", DOW, by_dow.avg.values)]:
    f, a = plt.subplots(figsize=(8, 4.6)); bar(a, lab, vals, "Average price — " + name.split("_by_")[1].replace("dow", "day of week"), int(np.argmax(vals))); save(f, name)


# careful: the scraper only ran from 11 Apr to 22 Aug, so April trips were mostly seen a few days
# before departure and October trips ~50 days before. Raw month averages mix up month and lead
# time, so compare the months again at the same lead time (searched 15-30 days ahead).

lead_m = df.group_by("month").agg(pl.col("days_to_departure").mean().alias("mean_lead")).sort("month").to_pandas().set_index("month")["mean_lead"]
same = (df.filter((pl.col("days_to_departure") >= 15) & (pl.col("days_to_departure") <= 30))
          .group_by("month").agg(pl.col("price").mean().alias("avg"), pl.len().alias("rows")).sort("month").to_pandas().set_index("month"))
same = same[same.rows >= 5000]
cmp_ = pd.DataFrame({"all searches": by_month.avg, "mean lead (days)": lead_m, "searched 15–30 days ahead": same.avg})
cmp_.index = [MONTHS[m] for m in cmp_.index]; print(cmp_.round(1))
RESULTS["month_vs_lead"] = cmp_.round(2).to_dict(orient="index")
fig, ax = plt.subplots(figsize=(11, 5)); x = np.arange(len(cmp_)); w = 0.38
ax.bar(x - w/2, cmp_["all searches"], w, color="#9dc8f7", label="All searches (any lead time)")
ax.bar(x + w/2, cmp_["searched 15–30 days ahead"].fillna(0), w, color=BLUE, label="Searched 15–30 days ahead")
for i, (a, b, l) in enumerate(zip(cmp_["all searches"], cmp_["searched 15–30 days ahead"], cmp_["mean lead (days)"])):
    ax.text(i - w/2, a + 0.8, f"€{a:.0f}", ha="center", fontsize=10)
    ax.text(i + w/2, (0 if np.isnan(b) else b) + 0.8, "no data" if np.isnan(b) else f"€{b:.0f}", ha="center", fontsize=10)
ax.set_xticks(x, [f"{m}\navg lead {l:.0f} d" for m, l in zip(cmp_.index, cmp_["mean lead (days)"])]); ax.set_ylim(0, 82); ax.yaxis.set_major_formatter(euro); ax.legend(loc="upper right", ncols=2)
ax.set(title="At the same lead time, the month-to-month gap shrinks")
save(fig, "04_month_vs_same_lead")

# price vs lead time, overall and for the two main fares
lead_curve = (df.filter(pl.col("days_to_departure") <= 60)
                .with_columns(pl.col("days_to_departure").floor().cast(pl.Int32).alias("d"))
                .group_by("d", "fare").agg(pl.col("price").mean().alias("avg"), pl.len().alias("n")).to_pandas())
overall = (df.filter(pl.col("days_to_departure") <= 60).with_columns(pl.col("days_to_departure").floor().cast(pl.Int32).alias("d"))
             .group_by("d").agg(pl.col("price").mean().alias("avg")).sort("d").to_pandas())
fig, ax = plt.subplots()
ax.plot(overall.d, overall.avg, color=BLUE, lw=2.5, label="All fares")
for fare, c in [("Promo", ORANGE), ("Flexible", AQUA)]:
    s = lead_curve[lead_curve.fare == fare].sort_values("d"); ax.plot(s.d, s.avg, color=c, lw=2, label=fare)
    ax.text(-0.8, s.avg.iloc[0], f"{fare} €{s.avg.iloc[0]:.0f}", color=INK, va="center", fontsize=10)
ax.text(-0.8, overall.avg.iloc[0], f"All €{overall.avg.iloc[0]:.0f}", color=INK, va="center", fontsize=10)
ax.set_xlim(61, -7); ax.yaxis.set_major_formatter(euro)
ax.set(title="Tickets get more expensive as departure approaches", xlabel="Days before departure (search date → travel date)", ylabel="Average price")
ax.legend(loc="upper left")
save(fig, "07_price_vs_lead_time")
o = overall.set_index("d").avg
RESULTS["lead_effect"] = dict(avg_60d=round(o.loc[55:60].mean(), 2), avg_30d=round(o.loc[28:32].mean(), 2), avg_0_2d=round(o.loc[0:2].mean(), 2))
print(RESULTS["lead_effect"])

corr = df.select(["price"] + NUM).sample(n=500_000, seed=SEED).to_pandas().corr()
fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=55, ha="right"); ax.set_yticks(range(len(corr)), corr.columns); ax.grid(False)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(corr.iloc[i, j]) > 0.6 else INK)
fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Correlation of numeric features with price and with each other")
save(fig, "08_correlation_heatmap")
RESULTS["corr_with_price"] = corr["price"].drop("price").round(3).to_dict()
print(corr["price"].sort_values())

fig, axs = plt.subplots(2, 2, figsize=(13, 8))
for ax, col in zip(axs.flat, ["route", "train_type", "train_class", "fare"]):
    vc = df[col].value_counts().sort("count", descending=True).head(8).to_pandas().iloc[::-1]
    ax.barh(vc[col], vc["count"] / 1e6, color=BLUE, height=0.6); ax.set_title(col.replace("_", " ").title()); ax.set_xlabel("Rows (millions)")
save(fig, "09_category_counts")


# ======================================================================
# 6. Sampling
# ======================================================================
# 7.08M rows is too much to fit four models on a laptop in reasonable time (KNN especially),
# so the models use a random sample of 1M rows. Check that every month keeps its share.
# (SMOTE doesn't apply here, there are no classes to balance.)

full_share = df.group_by("month").len().sort("month").to_pandas().set_index("month")["len"] / df.height * 100
s = df.sample(n=SAMPLE_SIZE, seed=SEED).to_pandas()
samp_share = s.month.value_counts(normalize=True).sort_index() * 100
rep = pd.DataFrame({"full data %": full_share.round(2), "sample %": samp_share.round(2)}); rep.index = [MONTHS[m] for m in rep.index]
rep["difference (pp)"] = (rep["sample %"] - rep["full data %"]).round(2)
print(rep); RESULTS["representativeness"] = rep.to_dict(orient="index")


# ======================================================================
# 7. Train / validation / test split by date
# ======================================================================
# Split by departure date, not randomly. The same train is scraped on many days in a row, so a
# random split would put almost identical rows in train and test and the score would look too
# good (same problem as the 'sequential frames' example on lecture slide 185a).
# Test = last 20% of departure dates, only used once at the end.
# Validation = last 15% of the training period, for tuning and feature selection.
# No group structure like patients in hospitals here; the dependency is over time, which is
# exactly what the date split takes care of.

s = s.sort_values("start_date", kind="stable").reset_index(drop=True)
days = pd.to_datetime(s["dep_day"])
cum = days.value_counts().sort_index().cumsum() / len(s)
cutoff = cum[cum >= 0.80].index[0]
train = s[days < cutoff].copy(); test = s[days >= cutoff].copy()
tdays = pd.to_datetime(train["dep_day"]); tcum = tdays.value_counts().sort_index().cumsum() / len(train)
val_cut = tcum[tcum >= 0.85].index[0]
sub = train[tdays < val_cut].copy(); val = train[tdays >= val_cut].copy()
print(f"Test cutoff {cutoff.date()} | train {len(train):,} ({len(train)/len(s)*100:.1f}%) | test {len(test):,} ({len(test)/len(s)*100:.1f}%)")
print(f"Validation cutoff {val_cut.date()} | sub-train {len(sub):,} | validation {len(val):,}")
print("Test months:", test.month.value_counts().sort_index().rename(MONTHS).to_dict())
RESULTS["split"] = dict(test_cutoff=str(cutoff.date()), val_cutoff=str(val_cut.date()), train=len(train), test=len(test), sub=len(sub), val=len(val),
                        train_pct=round(len(train)/len(s)*100, 1), test_pct=round(len(test)/len(s)*100, 1),
                        test_months={MONTHS[k]: int(v) for k, v in test.month.value_counts().sort_index().items()},
                        train_first=str(days.min().date()), test_last=str(days.max().date()))

wk = s.assign(week=days.dt.to_period("W").dt.start_time, part=np.where(days >= cutoff, "Test (20%)", np.where(days >= val_cut, "Validation", "Training")))
wk = wk.groupby(["week", "part"]).size().unstack(fill_value=0)[["Training", "Validation", "Test (20%)"]]
fig, ax = plt.subplots(figsize=(11, 4.6))
bottom = np.zeros(len(wk))
for part, c in [("Training", BLUE), ("Validation", YELLOW), ("Test (20%)", ORANGE)]:
    ax.bar(wk.index, wk[part] / 1000, bottom=bottom, width=5.5, color=c, label=part); bottom += wk[part].values / 1000
ax.axvline(cutoff, color=INK, lw=1.5, ls="--"); ax.text(cutoff, ax.get_ylim()[1] * 0.92, f"  cutoff {cutoff:%d %b}", color=INK)
ax.legend(loc="upper right"); ax.set(title="Chronological split: the model is tested on later departures it never saw", ylabel="Rows (thousands)", xlabel="Departure week")
save(fig, "13_chronological_split")


# ======================================================================
# 8. Pre-processing (everything fitted on training rows only)
# ======================================================================

def preprocessor(cat, num, scale):
    """Imputers, one-hot encoder and (optionally) scaler; fitted inside each model's Pipeline on training rows only."""
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.001, sparse_output=False))])
    num_steps = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([("cat", cat_pipe, cat), ("num", Pipeline(num_steps), num)])
# scaling only for KNN (distances) and linear regression (coefficients); trees don't care about scale
y = lambda d: np.log1p(d["price"].values)          # predict log(1 + price), see section 3

def metrics(y_true, y_pred):
    err = np.abs(y_pred - y_true) / y_true
    return dict(MAE=mean_absolute_error(y_true, y_pred), RMSE=float(np.sqrt(mean_squared_error(y_true, y_pred))),
                R2=r2_score(y_true, y_pred), MAPE=float(err.mean() * 100),
                within10=float((err <= 0.10).mean() * 100), within20=float((err <= 0.20).mean() * 100))


# ======================================================================
# 9. Feature selection
# ======================================================================
# Train a quick LightGBM model on the sub-training rows, then shuffle one feature at a time on the
# validation rows and see how much worse the predictions get (permutation importance).
# Not using the built-in tree importances: they're measured on the training data and prefer
# features with lots of possible split points.

FEATS = CAT + NUM
fs_model = Pipeline([("prep", preprocessor(CAT, NUM, False)),
                     ("model", lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=127, random_state=SEED, verbose=-1))])
fs_model.fit(sub[FEATS], y(sub))
val_small = val.sample(n=min(60_000, len(val)), random_state=SEED)
t0 = time.time()
pi = permutation_importance(fs_model, val_small[FEATS], y(val_small), n_repeats=3, random_state=SEED, scoring="neg_mean_absolute_error", n_jobs=1)
imp = pd.Series(pi.importances_mean, index=FEATS).sort_values(ascending=False)
print(f"({time.time()-t0:.0f}s)"); print(imp.round(4))
pos = imp.clip(lower=0); cumshare = pos.cumsum() / pos.sum()
cum95 = list(cumshare[cumshare.shift(fill_value=0) < 0.95].index)
print("A 95% cumulative-importance cut would keep only:", cum95)
RESULTS["cum95_would_keep"] = cum95


# The 95% cumulative-importance cut I had planned doesn't work here:
#  - it would drop days_to_departure (lead time), which is what the whole question is about
#  - the validation window is 3 weeks of July, so month/quarter/season can't change inside it
#    and their importance comes out as 0 no matter what
# So: keep a feature if shuffling it raises the error by more than 0.001, and test the month
# features separately by predicting a month the model has never seen
# (train Apr-May -> predict June, train Apr-Jun -> predict July).

MONTH_GROUP = ["month", "quarter", "season", "day_of_year", "month_sin", "month_cos"]
def fit_score(trn, vld, cats, nums):
    m = Pipeline([("prep", preprocessor(cats, nums, False)), ("model", lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=127, random_state=SEED, verbose=-1))])
    m.fit(trn[cats + nums], y(trn)); return metrics(vld["price"].values, np.expm1(m.predict(vld[cats + nums])))["MAPE"]
tdate = pd.to_datetime(train["dep_day"])
folds = [("predict June (train Apr–May)", tdate < "2019-06-01", (tdate >= "2019-06-01") & (tdate < "2019-07-01")),
         ("predict July (train Apr–Jun)", tdate < "2019-07-01", tdate >= "2019-07-01")]
nomonth_cat = [c for c in CAT if c not in MONTH_GROUP]; nomonth_num = [c for c in NUM if c not in MONTH_GROUP]
abl = []
for name, tr_mask, va_mask in folds:
    trn, vld = train[tr_mask].sample(n=min(300_000, tr_mask.sum()), random_state=SEED), train[va_mask]
    abl.append(dict(fold=name, with_month=fit_score(trn, vld, CAT, NUM), without_month=fit_score(trn, vld, nomonth_cat, nomonth_num)))
    print(abl[-1])
abl = pd.DataFrame(abl); RESULTS["month_ablation"] = abl.round(2).to_dict(orient="records")
keep_month = abl.with_month.mean() < abl.without_month.mean() - 0.1
print("Keep calendar-month features:", keep_month)

fig, ax = plt.subplots(figsize=(9, 4.6)); x = np.arange(len(abl)); w = 0.36
ax.bar(x - w/2, abl.with_month, w, color=ORANGE, label="with month / quarter / season features")
ax.bar(x + w/2, abl.without_month, w, color=BLUE, label="without them")
for i, r in abl.iterrows():
    ax.text(i - w/2, r.with_month + 0.2, f"{r.with_month:.1f}%", ha="center"); ax.text(i + w/2, r.without_month + 0.2, f"{r.without_month:.1f}%", ha="center")
ax.set_xticks(x, abl.fold); ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0)); ax.set_ylim(0, max(abl.max(numeric_only=True)) * 1.3)
ax.legend(loc="upper left"); ax.set(title="Does knowing the month help predict an unseen month?", ylabel="MAPE (lower is better)")
save(fig, "14b_month_feature_test")

SELECTED = [f for f in FEATS if f not in MONTH_GROUP and imp[f] > 0.001] + (MONTH_GROUP if keep_month else [])
DROPPED = [f for f in FEATS if f not in SELECTED]
print("Selected:", SELECTED); print("Dropped:", DROPPED)
RESULTS["importance"] = imp.round(5).to_dict(); RESULTS["selected"] = SELECTED; RESULTS["dropped"] = DROPPED

fig, ax = plt.subplots(figsize=(10, 6.2))
show = imp.iloc[::-1]
ax.barh(show.index, show.values, color=[BLUE if f in SELECTED else "#bbbbbb" for f in show.index], height=0.65)
ax.axvline(0, color=INK2, lw=1)
ax.set(title="What drives price? Permutation importance on validation dates", xlabel="Increase in validation error (MAE of log price) when the feature is shuffled")
ax.text(0.98, 0.04, "blue = kept   grey = dropped", transform=ax.transAxes, ha="right", color=INK2)
save(fig, "14_feature_importance")


# Check the selected features in two ways:
#  - on the July validation window all features look better, but early July is already in the
#    training rows there, so month = 7 isn't really new
#  - on the two unseen-month folds (June, July), which is how the model is actually used
# Rule (fixed before looking at the test set): only go back to all features if the selected
# set is worse on the unseen months by more than 0.2 MAPE points.

SEL_CAT = [f for f in CAT if f in SELECTED]; SEL_NUM = [f for f in NUM if f in SELECTED]
def val_score(cats, nums):
    m = Pipeline([("prep", preprocessor(cats, nums, False)), ("model", lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=127, random_state=SEED, verbose=-1))])
    m.fit(sub[cats + nums], y(sub)); return metrics(val["price"].values, np.expm1(m.predict(val[cats + nums])))
v_all, v_sel = val_score(CAT, NUM), val_score(SEL_CAT, SEL_NUM)
print("3-week validation window, all features :", round(v_all["MAPE"], 2), "| selected:", round(v_sel["MAPE"], 2))
fold_all, fold_sel = [], []
for name, tr_mask, va_mask in folds:
    trn, vld = train[tr_mask].sample(n=min(300_000, tr_mask.sum()), random_state=SEED), train[va_mask]
    fold_all.append(fit_score(trn, vld, CAT, NUM)); fold_sel.append(fit_score(trn, vld, SEL_CAT, SEL_NUM))
    print(f"{name}: all {fold_all[-1]:.2f}% | selected {fold_sel[-1]:.2f}%")
RESULTS["fs_check"] = dict(window_all=v_all["MAPE"], window_selected=v_sel["MAPE"],
                           folds_all=fold_all, folds_selected=fold_sel, folds=[f[0] for f in folds])
if np.mean(fold_sel) > np.mean(fold_all) + 0.2:
    print("Selected set is worse on unseen months -> keep all features"); SEL_CAT, SEL_NUM = CAT, NUM; RESULTS["fs_used"] = "all"
else:
    RESULTS["fs_used"] = "selected"
X = SEL_CAT + SEL_NUM
print("Features used by all models:", X)


# ======================================================================
# 10. Four models, tuned on the validation window
# ======================================================================
# linear regression - baseline: is a straight line enough?          (scaled, nothing to tune)
# KNN               - similar trips should cost similar prices       (scaled, tune k)
# random forest     - many deep trees averaged, picks up class x route x fare
#                     interactions                                   (not scaled, tune min leaf size)
# LightGBM          - boosted trees, usually strong on tabular data  (not scaled, tune leaves,
#                     number of trees by early stopping)
# The final model is picked on the VALIDATION score, not the test score.
#
# Not tried:
#  - ridge/lasso: plain linear regression already underfits a lot (~15% vs ~8%), the problem is
#    the straight-line form, shrinking the coefficients won't fix that
#  - neural net: trees are the stronger default for this kind of tabular data, and an MLP needs
#    a lot more tuning
#  - SVR: too slow with this many rows, no real advantage over KNN or the trees

tuning = {}
# KNN keeps all rows in memory, so use a 200k reference set (otherwise predicting takes forever)
knn_sub = sub.sample(n=min(KNN_REFERENCE, len(sub)), random_state=SEED); val_k = val.sample(n=min(40_000, len(val)), random_state=SEED)
for k in [5, 15, 30]:
    m = Pipeline([("prep", preprocessor(SEL_CAT, SEL_NUM, True)), ("model", KNeighborsRegressor(n_neighbors=k, n_jobs=-1))]).fit(knn_sub[X], y(knn_sub))
    tuning[f"KNN k={k}"] = metrics(val_k["price"].values, np.expm1(m.predict(val_k[X])))["MAPE"]; print(f"KNN k={k}: val MAPE {tuning[f'KNN k={k}']:.2f}")
best_k = min([5, 15, 30], key=lambda k: tuning[f"KNN k={k}"])
# Random forest
for leaf in [3, 10, 30]:
    m = Pipeline([("prep", preprocessor(SEL_CAT, SEL_NUM, False)),
                  ("model", RandomForestRegressor(n_estimators=60, min_samples_leaf=leaf, max_features=0.5, max_samples=0.3, n_jobs=-1, random_state=SEED))]).fit(sub[X], y(sub))
    tuning[f"RF leaf={leaf}"] = metrics(val["price"].values, np.expm1(m.predict(val[X])))["MAPE"]; print(f"RF leaf={leaf}: val MAPE {tuning[f'RF leaf={leaf}']:.2f}")
best_leaf = min([3, 10, 30], key=lambda l: tuning[f"RF leaf={l}"])
# Gradient boosting with early stopping on validation
prep_gb = preprocessor(SEL_CAT, SEL_NUM, False).fit(sub[X])
Xs, Xv = prep_gb.transform(sub[X]), prep_gb.transform(val[X])
gb_best = {}
for leaves in [31, 127, 255]:
    m = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.05, num_leaves=leaves, min_child_samples=40, random_state=SEED, verbose=-1)
    m.fit(Xs, y(sub), eval_set=[(Xv, y(val))], eval_metric="l1", callbacks=[lgb.early_stopping(50, verbose=False)])
    tuning[f"GB leaves={leaves}"] = metrics(val["price"].values, np.expm1(m.predict(Xv)))["MAPE"]; gb_best[leaves] = m.best_iteration_
    print(f"GB leaves={leaves}: val MAPE {tuning[f'GB leaves={leaves}']:.2f} (stopped at {m.best_iteration_} trees)")
best_leaves = min([31, 127, 255], key=lambda l: tuning[f"GB leaves={l}"]); best_trees = gb_best[best_leaves]
lin = Pipeline([("prep", preprocessor(SEL_CAT, SEL_NUM, True)), ("model", LinearRegression())]).fit(sub[X], y(sub))
tuning["Linear"] = metrics(val["price"].values, np.expm1(lin.predict(val[X])))["MAPE"]
print("Linear: val MAPE", round(tuning["Linear"], 2))
RESULTS["tuning"] = {k: round(v, 2) for k, v in tuning.items()}
RESULTS["chosen_params"] = dict(knn_k=best_k, rf_leaf=best_leaf, gb_leaves=best_leaves, gb_trees=int(best_trees))
val_best = {"Linear regression": tuning["Linear"], "KNN": tuning[f"KNN k={best_k}"], "Random forest": tuning[f"RF leaf={best_leaf}"], "Gradient boosting": tuning[f"GB leaves={best_leaves}"]}
CHOSEN = min(val_best, key=val_best.get); RESULTS["val_best"] = {k: round(v, 2) for k, v in val_best.items()}; RESULTS["chosen_model"] = CHOSEN
print("Chosen on validation:", CHOSEN, RESULTS["chosen_params"])


# ======================================================================
# 11. Fit on the full training period, evaluate ONCE on the test set
# ======================================================================

knn_train = train.sample(n=min(KNN_REFERENCE, len(train)), random_state=SEED)
models = {
    "Linear regression": (Pipeline([("prep", preprocessor(SEL_CAT, SEL_NUM, True)), ("model", LinearRegression())]), train),
    "KNN": (Pipeline([("prep", preprocessor(SEL_CAT, SEL_NUM, True)), ("model", KNeighborsRegressor(n_neighbors=best_k, n_jobs=-1))]), knn_train),
    "Random forest": (Pipeline([("prep", preprocessor(SEL_CAT, SEL_NUM, False)),
                                ("model", RandomForestRegressor(n_estimators=100, min_samples_leaf=best_leaf, max_features=0.5, max_samples=0.3, n_jobs=-1, random_state=SEED))]), train),
    "Gradient boosting": (Pipeline([("prep", preprocessor(SEL_CAT, SEL_NUM, False)),
                                    ("model", lgb.LGBMRegressor(n_estimators=best_trees, learning_rate=0.05, num_leaves=best_leaves, min_child_samples=40, random_state=SEED, verbose=-1))]), train),
}
rows, preds = [], {}
for name, (m, data) in models.items():
    t0 = time.time(); m.fit(data[X], y(data)); fit_s = time.time() - t0
    t0 = time.time(); p = np.expm1(m.predict(test[X])); pred_s = time.time() - t0
    preds[name] = p
    tr_eval = train.sample(n=100_000, random_state=SEED)
    tr_m = metrics(tr_eval["price"].values, np.expm1(m.predict(tr_eval[X])))
    te_m = metrics(test["price"].values, p)
    rows.append(dict(model=name, **{f"test_{k}": v for k, v in te_m.items()}, train_MAPE=tr_m["MAPE"], train_R2=tr_m["R2"], fit_s=fit_s, predict_s=pred_s))
    print(f"{name:18s} test MAPE {te_m['MAPE']:.2f}% | MAE €{te_m['MAE']:.2f} | RMSE €{te_m['RMSE']:.2f} | R² {te_m['R2']:.3f} | ±10% {te_m['within10']:.1f}% | train MAPE {tr_m['MAPE']:.2f}%")
res = pd.DataFrame(rows).set_index("model")
RESULTS["test_results"] = res.round(3).to_dict(orient="index")
# naive baseline: median training price for the same route + class + fare (no ML at all)
key = ["route", "train_class", "fare"]
med = train.groupby(key)["price"].median().rename("naive")
naive = test.join(med, on=key)["naive"].fillna(train["price"].median()).values
RESULTS["naive_benchmark"] = metrics(test["price"].values, naive); print("Naive (median of route+class+fare):", {k: round(v, 2) for k, v in RESULTS["naive_benchmark"].items()})
print(res.round(3))


# ======================================================================
# 11b. Confidence intervals and the naive baseline
# ======================================================================
# One MAPE number on its own isn't enough, so every test metric gets a 95% confidence interval.
# The simple bootstrap (resample the 203,829 test rows one by one) assumes the rows are
# independent, which they aren't (same trains quoted on many days). So I resample whole
# departure DAYS instead (2,000 times), all rows of a day stay together. The row-level version
# is printed too, just to compare.
# Both models are scored on the same resampled days, so the difference between two models gets
# its own interval too. If it includes 0, they can't be told apart.
# Naive baseline = median training price of the same route + class + fare (a lookup table).

y_test = test["price"].values
day_codes, day_index = np.unique(test["dep_day"].astype(str).values, return_inverse=True)
n_days = len(day_codes); N_BOOT = 2000
rng = np.random.default_rng(SEED)
W = np.stack([np.bincount(rng.integers(0, n_days, n_days), minlength=n_days) for _ in range(N_BOOT)]).astype(float)
W_full = np.ones((1, n_days))                                   # the real test set = every day once
def day_sums(v): return np.bincount(day_index, weights=v, minlength=n_days)
CNT, ST, ST2 = day_sums(np.ones_like(y_test)), day_sums(y_test), day_sums(y_test ** 2)
def metrics_by_weights(p, w):
    """MAPE, MAE, RMSE, R² for every row of day weights w (one row = one bootstrap resample)."""
    ape, ae, se = day_sums(np.abs(p - y_test) / y_test), day_sums(np.abs(p - y_test)), day_sums((p - y_test) ** 2)
    n = w @ CNT; sst = w @ ST2 - (w @ ST) ** 2 / n
    return {"MAPE": w @ ape / n * 100, "MAE": w @ ae / n, "RMSE": np.sqrt(w @ se / n), "R2": 1 - (w @ se) / sst}
ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

all_preds = {"Naive baseline": naive, **preds}
BOOT = {name: metrics_by_weights(p, W) for name, p in all_preds.items()}
POINT = {name: {k: float(v[0]) for k, v in metrics_by_weights(p, W_full).items()} for name, p in all_preds.items()}
CI = {name: {k: ci(v) for k, v in b.items()} for name, b in BOOT.items()}
ci_table = pd.DataFrame({name: {"MAPE %": f"{POINT[name]['MAPE']:.1f} [{CI[name]['MAPE'][0]:.1f}–{CI[name]['MAPE'][1]:.1f}]",
                                "MAE €": f"{POINT[name]['MAE']:.2f} [{CI[name]['MAE'][0]:.2f}–{CI[name]['MAE'][1]:.2f}]",
                                "RMSE €": f"{POINT[name]['RMSE']:.2f} [{CI[name]['RMSE'][0]:.2f}–{CI[name]['RMSE'][1]:.2f}]",
                                "R²": f"{POINT[name]['R2']:.3f} [{CI[name]['R2'][0]:.3f}–{CI[name]['R2'][1]:.3f}]"} for name in all_preds}).T
print(f"Test set: {len(y_test):,} rows on {n_days} departure days; 95% CIs from {N_BOOT:,} day-block resamples")
print(ci_table)
RESULTS["test_ci"] = CI; RESULTS["test_point"] = POINT; RESULTS["test_days"] = int(n_days)

# the simple row-level bootstrap, just to show how much too narrow it is
ape_chosen = np.abs(preds[CHOSEN] - y_test) / y_test * 100
rr = np.random.default_rng(SEED)
row_boot = np.array([ape_chosen[rr.integers(0, len(ape_chosen), len(ape_chosen))].mean() for _ in range(500)])
RESULTS["ci_row_vs_day"] = {"row_level": ci(row_boot), "day_level": CI[CHOSEN]["MAPE"]}
print(f"\n{CHOSEN} MAPE 95% CI - row-level bootstrap: {ci(row_boot)[0]:.2f}–{ci(row_boot)[1]:.2f}%  |  day-block bootstrap: {CI[CHOSEN]['MAPE'][0]:.2f}–{CI[CHOSEN]['MAPE'][1]:.2f}%")

# paired differences: both models scored on the same resampled days
other = "Gradient boosting" if CHOSEN != "Gradient boosting" else "Random forest"
pairs = {f"{CHOSEN} − {other}": (CHOSEN, other), f"{CHOSEN} − Naive baseline": (CHOSEN, "Naive baseline")}
PAIRED = {}
for label, (a, b) in pairs.items():
    d = BOOT[a]["MAPE"] - BOOT[b]["MAPE"]
    PAIRED[label] = dict(point=POINT[a]["MAPE"] - POINT[b]["MAPE"], ci=ci(d), share_a_better=float((d < 0).mean() * 100))
    print(f"{label}: {PAIRED[label]['point']:+.2f} MAPE points, 95% CI [{PAIRED[label]['ci'][0]:+.2f}, {PAIRED[label]['ci'][1]:+.2f}]"
          f" - {a} better in {PAIRED[label]['share_a_better']:.0f}% of resamples")
RESULTS["paired_diff"] = PAIRED

order = ["Linear regression", "KNN", "Random forest", "Gradient boosting"]
order_full = ["Naive baseline"] + order

fig, axs = plt.subplots(1, 4, figsize=(14, 5))          # size chosen so the labels are still readable on a slide
panels = [("MAPE", "MAPE (lower is better)", "{:.1f}%"), ("MAE", "MAE (lower is better)", "€{:.2f}"),
          ("RMSE", "RMSE (lower is better)", "€{:.2f}"), ("R2", "R² (higher is better)", "{:.3f}")]
labels = ["Lookup", "Linear", "KNN", "Forest", "Boost"]   # short names so they fit under the bars
for ax, (mkey, title, fmt) in zip(axs, panels):
    vals = np.array([POINT[o][mkey] for o in order_full])
    lo = np.array([CI[o][mkey][0] for o in order_full]); hi = np.array([CI[o][mkey][1] for o in order_full])
    err = np.vstack([vals - lo, hi - vals]); err[err < 0] = 0
    colors = ["#bbbbbb"] + [ORANGE if o == CHOSEN else BLUE for o in order]
    ax.bar(range(5), vals, color=colors, width=0.62, yerr=err, capsize=4,
           error_kw=dict(ecolor=INK2, elinewidth=1.2))
    for i, v in enumerate(vals): ax.text(i, hi[i] + (hi.max() - lo.min()) * 0.03, fmt.format(v), ha="center", va="bottom", fontsize=12.5)
    ax.set_xticks(range(5), labels, fontsize=11.5); ax.tick_params(axis="y", labelsize=12); ax.set_title(title, fontsize=15)
    span = hi.max() - min(0, lo.min())
    ax.set_ylim(min(0, lo.min() * 1.05), hi.max() + span * 0.18)
fig.suptitle("Test set with 95% confidence intervals (day-block bootstrap) · grey = naive lookup, orange = model chosen on validation", x=0.01, ha="left", fontsize=15.5, fontweight="bold")
save(fig, "15_model_comparison")

BEST = res["test_MAPE"].idxmin(); RESULTS["best_on_test"] = BEST
p_best = preds[CHOSEN]; test = test.assign(pred=p_best, abs_pct=np.abs(p_best - test["price"].values) / test["price"].values * 100)
print("Best on test:", BEST, "| chosen on validation:", CHOSEN)
pts = test.sample(n=25_000, random_state=SEED)
fig, ax = plt.subplots(figsize=(8, 7.5))
hb = ax.hexbin(pts["price"], pts["pred"], gridsize=70, cmap="Blues", mincnt=1, bins="log", extent=(0, 250, 0, 250))
ax.plot([0, 250], [0, 250], color=ORANGE, lw=2, ls="--"); ax.text(160, 150, "perfect prediction", color=INK, rotation=45, ha="center", va="top")
ax.set(xlim=(0, 250), ylim=(0, 250), xlabel="Actual price", ylabel="Predicted price",
       title=f"{CHOSEN}: actual vs predicted (test set)"); ax.xaxis.set_major_formatter(euro); ax.yaxis.set_major_formatter(euro); ax.set_aspect("equal")
fig.colorbar(hb, ax=ax, shrink=0.75, label="tickets (log scale)")
save(fig, "16_actual_vs_predicted")

fig, ax = plt.subplots()
resid = pts["pred"] - pts["price"]
ax.scatter(pts["pred"], resid, s=4, alpha=0.15, color=BLUE, edgecolors="none")
binned = pts.assign(r=resid, b=pd.cut(pts["pred"], np.arange(0, 260, 10))).groupby("b", observed=True)["r"].mean()
ax.plot([iv.mid for iv in binned.index], binned.values, color=ORANGE, lw=2.5, label="average error")
ax.axhline(0, color=INK, lw=1); ax.set_ylim(-80, 80); ax.set_xlim(0, 220)
ax.xaxis.set_major_formatter(euro); ax.yaxis.set_major_formatter(euro); ax.legend(loc="upper right")
ax.set(title="Residuals: prediction error by predicted price (test set)", xlabel="Predicted price", ylabel="Predicted − actual")
save(fig, "17_residuals")


# ======================================================================
# 11c. What can the model predict, and what not?
# ======================================================================
# The question it answers: for this route / train / class / fare, leaving on this weekday at this
# hour, what price will I see if I search N days before? (only for dates after the training data)
# Two checks: actual vs predicted by lead time for the 3 busiest services, and a few example queries.
# What it can't answer because it's not in the data: winter / Christmas / Easter prices
# (no departures before 12 Apr or after 20 Oct 2019), year-on-year changes (one year only),
# prices after the 2020 market opening, whether a ticket sells out (those rows were removed),
# and routes other than the 8 in the file.

chosen_pipe = models[CHOSEN][0]
LEAD_BINS = [0, 3, 8, 15, 31, 46, 61]; LEAD_LABELS = ["0–2", "3–7", "8–14", "15–30", "31–45", "46–60"]
test["lead_bin"] = pd.cut(test["days_to_departure"], LEAD_BINS, right=False, labels=LEAD_LABELS)
SERVICES = [("MADRID–BARCELONA", "AVE", "Turista", "Promo"), ("MADRID–SEVILLA", "AVE", "Turista", "Promo"),
            ("MADRID–VALENCIA", "AVE", "Turista", "Promo")]
fig, axs = plt.subplots(1, 3, figsize=(13.5, 5), sharey=True)   # also sized for the slides
curves = {}
for ax, (r_, tt, cl, fa) in zip(axs, SERVICES):
    d = test[(test.route == r_) & (test.train_type == tt) & (test.train_class == cl) & (test.fare == fa)]
    g = d.groupby("lead_bin", observed=True).agg(actual=("price", "mean"), pred=("pred", "mean"), n=("price", "size"))
    g = g.loc[[l for l in LEAD_LABELS[::-1] if l in g.index]]          # far ahead on the left, last minute on the right
    x = np.arange(len(g))
    ax.plot(x, g.actual, color=BLUE, lw=2, marker="o", ms=8, label="actual average")
    ax.plot(x, g.pred, color=ORANGE, lw=2, ls="--", marker="o", ms=8, label="predicted average")
    ax.set_xticks(x, g.index.astype(str), fontsize=13); ax.tick_params(axis="y", labelsize=13); ax.set_xlabel("Days searched before departure", fontsize=13)
    ax.set_title(f"{r_.title()} · {tt} {cl} {fa}", fontsize=14); ax.yaxis.set_major_formatter(euro)
    curves[r_] = dict(MAPE=float(d["abs_pct"].mean()), rows=int(len(d)),
                      by_lead=g.round(2).reset_index().astype({"lead_bin": str}).to_dict(orient="records"))
axs[0].set_ylabel("Average price, test months", fontsize=13); axs[2].legend(loc="upper left", fontsize=13)
fig.suptitle("Actual vs predicted price by days searched before departure (test months, 26 Jul – 20 Oct)", x=0.01, ha="left", fontsize=16, fontweight="bold")
save(fig, "21_prediction_by_lead_time")
RESULTS["lead_curves"] = curves

# example queries: Madrid-Barcelona, AVE, Turista, Promo, Friday 13 Sep 2019 at 08:30
def query_row(route, train_type, train_class, fare, dep, lead_days, duration_h):
    dep = pd.Timestamp(dep); m, dow = dep.month, dep.dayofweek
    return dict(route=route, train_type=train_type, train_class=train_class, fare=fare, season=SEASON[m],
                days_to_departure=float(lead_days), month=m, quarter=dep.quarter, day_of_week=dow, is_weekend=int(dow >= 5),
                day_of_year=dep.dayofyear, dep_hour=dep.hour + dep.minute / 60, duration_h=duration_h,
                month_sin=np.sin(2 * np.pi * m / 12), month_cos=np.cos(2 * np.pi * m / 12),
                dow_sin=np.sin(2 * np.pi * dow / 7), dow_cos=np.cos(2 * np.pi * dow / 7))
svc = test[(test.route == "MADRID–BARCELONA") & (test.train_type == "AVE") & (test.train_class == "Turista") & (test.fare == "Promo")]
dur = float(svc["duration_h"].median())
queries = pd.DataFrame([query_row("MADRID–BARCELONA", "AVE", "Turista", "Promo", "2019-09-13 08:30", L, dur) for L in [45, 21, 7, 2]])
queries["predicted price €"] = np.expm1(chosen_pipe.predict(queries[X])).round(2)
svc_err = svc["abs_pct"]
print(f"Typical error for this service on the test set: MAPE {svc_err.mean():.1f}%, "
      f"half of its predictions within ±{svc_err.median():.1f}%, {(svc_err <= 10).mean() * 100:.0f}% within ±10%")
ex = queries[["days_to_departure", "predicted price €"]].rename(columns={"days_to_departure": "searched N days before"})
print(ex.to_string(index=False))
RESULTS["example_queries"] = dict(service="Madrid → Barcelona · AVE · Turista · Promo · Fri 13 Sep 2019 08:30",
                                  rows=ex.to_dict(orient="records"), service_MAPE=float(svc_err.mean()),
                                  service_median_ape=float(svc_err.median()), service_within10=float((svc_err <= 10).mean() * 100))


# Result: Valencia - the predicted curve follows the real rise towards departure.
# Sevilla - rises a bit too steeply in the middle.
# Barcelona - almost flat. In the training months (Apr-Jul) this service cost about 78-82 EUR
# no matter how early you searched, so that's what the model learned. In August, tickets bought
# far ahead were much cheaper (~61 EUR), which it never saw. Same with the example query: the
# prediction stays between ~77 and ~84 EUR whatever the lead time.


# ======================================================================
# 12. Accuracy by month, quarter and season
# ======================================================================
# test rows only. 'correct' here = within +-10% of the real price

def breakdown(col, label_map=None):
    g = test.groupby(col)
    t = pd.DataFrame({"tickets": g.size(), "actual_avg": g["price"].mean(), "pred_avg": g["pred"].mean(),
                      "MAE": g.apply(lambda d: np.abs(d.pred - d.price).mean()), "MAPE": g["abs_pct"].mean(),
                      "within10_%": g["abs_pct"].apply(lambda e: (e <= 10).mean() * 100),
                      "within20_%": g["abs_pct"].apply(lambda e: (e <= 20).mean() * 100),
                      "R2": g.apply(lambda d: r2_score(d.price, d.pred))})
    t["outside10_%"] = 100 - t["within10_%"]
    if label_map: t.index = [label_map[i] if not isinstance(label_map, list) else label_map[i] for i in t.index]
    return t.round(2)
bm = breakdown("month", MONTHS); bq = breakdown("quarter", {3: "Q3", 4: "Q4"}); bs = breakdown("season"); bd = breakdown("day_of_week", DOW)
bs = bs.loc[[x for x in ["Spring", "Summer", "Autumn"] if x in bs.index]]
for name, t in [("month", bm), ("quarter", bq), ("season", bs), ("day of week", bd)]: print(f"\nBy {name}\n", t)
RESULTS["by_month"] = bm.to_dict(orient="index"); RESULTS["by_quarter"] = bq.to_dict(orient="index")
RESULTS["by_season"] = bs.to_dict(orient="index"); RESULTS["by_dow"] = bd.to_dict(orient="index")

# monthly actual vs predicted for the whole period: training months are just the fit, test months are real forecasts
final = models[CHOSEN][0]
tr_s = train.sample(n=200_000, random_state=SEED); tr_s = tr_s.assign(pred=np.expm1(final.predict(tr_s[X])))
full = pd.concat([tr_s.assign(part="train"), test.assign(part="test")])
full["ym"] = pd.to_datetime(full["dep_day"]).dt.to_period("M")
mm = full.groupby(["ym", "part"]).agg(actual=("price", "mean"), pred=("pred", "mean"), n=("price", "size")).reset_index()
mm["part_order"] = (mm.part == "test").astype(int)
mm = mm.sort_values(["ym", "part_order"]).reset_index(drop=True)
def mlabel(r):
    m = r.ym.strftime("%b")
    if m == cutoff.strftime("%b"):
        m = f"{m} 1–{(cutoff - pd.Timedelta(days=1)).day}" if r.part == "train" else f"{m} {cutoff.day}–31"
    return f"{m}\n({r.part})"
mm["label"] = mm.apply(mlabel, axis=1)
fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(mm)); w = 0.38
ax.bar(x - w/2, mm.actual, w, color=BLUE, label="Actual average"); ax.bar(x + w/2, mm.pred, w, color=ORANGE, label="Predicted average")
for i, r in mm.iterrows():
    if r.part == "test": ax.axvspan(i - 0.5, i + 0.5, color="#f5f5f5", zorder=0)
    ax.text(i + w/2, r.pred + 0.8, f"€{r.pred:.0f}", ha="center", fontsize=9, color=INK2)
    ax.text(i - w/2, r.actual + 0.8, f"€{r.actual:.0f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(x, mm.label); ax.yaxis.set_major_formatter(euro); ax.set_ylim(0, 88); ax.legend(loc="upper right", ncols=2)
ax.set(title="Actual vs predicted average price by month (grey = unseen test months)")
save(fig, "18_actual_vs_pred_by_month")
RESULTS["monthly_full"] = mm.assign(ym=mm.ym.astype(str))[["ym", "part", "actual", "pred", "n"]].round(2).to_dict(orient="records")

fig, ax = plt.subplots(figsize=(8, 4.8)); x = np.arange(len(bq))
ax.bar(x - w/2, bq.actual_avg, w, color=BLUE, label="Actual average"); ax.bar(x + w/2, bq.pred_avg, w, color=ORANGE, label="Predicted average")
for i, (a, p_) in enumerate(zip(bq.actual_avg, bq.pred_avg)):
    ax.text(i - w/2, a + 0.8, f"€{a:.1f}", ha="center"); ax.text(i + w/2, p_ + 0.8, f"€{p_:.1f}", ha="center")
ax.set_xticks(x, [f"{q}\n({f'{cutoff:%d %b}–Sep' if q == 'Q3' else 'October'})" for q in bq.index]); ax.yaxis.set_major_formatter(euro); ax.set_ylim(0, 80)
ax.legend(loc="upper left", ncols=2); ax.set(title="Actual vs predicted average price by quarter (test)")
save(fig, "18b_actual_vs_pred_by_quarter")

fig, axs = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [len(bm), len(bs) + 0.6]})
for ax, t, title in [(axs[0], bm, "By month"), (axs[1], bs, "By season")]:
    x = np.arange(len(t))
    ax.bar(x, t["within10_%"], color=AQUA, width=0.6, label="within ±10% (correct)")
    ax.bar(x, t["outside10_%"], bottom=t["within10_%"], color="#dddddd", width=0.6, label="off by more than 10%")
    for i, (wv, mp) in enumerate(zip(t["within10_%"], t["MAPE"])):
        ax.text(i, wv / 2, f"{wv:.0f}%", ha="center", color="white", fontweight="bold")
        ax.text(i, 102, f"MAPE {mp:.1f}%", ha="center", fontsize=10, color=INK)
    ax.set_xticks(x, t.index); ax.set_ylim(0, 112); ax.yaxis.set_major_formatter(mtick.PercentFormatter()); ax.set_title(title, fontsize=13)
axs[0].legend(loc="lower left", bbox_to_anchor=(0, -0.28), ncols=2)
fig.suptitle("Share of test tickets predicted within ±10% of the real price", x=0.01, ha="left", fontsize=15, fontweight="bold")
save(fig, "19_accuracy_by_month_season")

fig, ax = plt.subplots(figsize=(9, 4.6)); x = np.arange(7)
ax.bar(x, bd["MAPE"], color=BLUE, width=0.6)
for i, v in enumerate(bd["MAPE"]): ax.text(i, v + 0.2, f"{v:.1f}%", ha="center")
ax.set_xticks(x, bd.index); ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0)); ax.set(title="Prediction error (MAPE) by day of week (test)")
save(fig, "20_mape_by_dow")


# ======================================================================
# 13. Summary
# ======================================================================

with open("out/results.json", "w") as f: json.dump(RESULTS, f, indent=1, default=str)
print(json.dumps({k: RESULTS[k] for k in ["chosen_model", "best_on_test", "chosen_params", "selected", "dropped"]}, indent=1))
print("\nTest metrics with 95% confidence intervals (day-block bootstrap):"); print(ci_table)
for k, v in PAIRED.items(): print(f"{k}: {v['point']:+.2f} MAPE points [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]")
print(res[["test_MAPE", "test_MAE", "test_RMSE", "test_R2", "test_within10", "test_within20", "train_MAPE"]].round(2))
