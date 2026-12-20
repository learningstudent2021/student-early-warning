"""Charts for the README and case study, in the portfolio's dark theme."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SURFACE, TEXT, MUTED, GRID = "#110f1f", "#ece9f7", "#a19dbb", "#2b2548"
C1, C2 = "#9d6bff", "#16a8c2"          # violet, cyan (validated pair on the dark surface)
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": TEXT, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 14, "legend.frameon": False,
})
pct = lambda v: f"{v * 100:.0f}%"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def bars(ax, labels, vals, color=C1, fmt=pct):
    b = ax.bar(labels, vals, color=color, width=0.62, zorder=2)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.012, fmt(v), ha="center", va="bottom", color=TEXT, fontsize=10)
    ax.grid(axis="x", visible=False)
    return b


df = pd.read_csv(ROOT / "data" / "features_week4.csv.gz")
m = json.loads((ROOT / "reports" / "metrics.json").read_text())
early = json.loads((ROOT / "reports" / "how_early.json").read_text())

# 1. regular log-ins vs outcome
cuts = [-1, 0, 5, 10, 15, 20, 28]
lab = ["0", "1–5", "6–10", "11–15", "16–20", "21–28"]
g = df.groupby(pd.cut(df.active_days, cuts, labels=lab), observed=False).at_risk.mean()
fig, ax = plt.subplots(figsize=(8, 4.2))
bars(ax, lab, g.values)
ax.set_title("Fewer days online in the first 4 weeks, more likely to fail or withdraw")
ax.set_xlabel("Days with any online activity, weeks 1–4"); ax.set_ylabel("Went on to fail or withdraw")
ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(lambda v, _: pct(v))
save(fig, "p3_active_days.png")

# 2. first assignment
def first_status(r):
    if r.assess_due == 0 and r.assess_submitted == 0: return "Not due yet"
    if r.assess_missed > 0: return "Missed"
    s = r.assess_avg_score
    return "Under 40" if s < 40 else ("40–69" if s < 70 else "70+")
df["first"] = df.apply(first_status, axis=1)
order = ["Missed", "Under 40", "40–69", "70+", "Not due yet"]
g = df.groupby("first").at_risk.mean().reindex(order)
n = df["first"].value_counts().reindex(order)
fig, ax = plt.subplots(figsize=(8, 4.2))
b = bars(ax, order, g.values)
b[-1].set_color(C2)
for r, k in zip(b, n.values):
    ax.text(r.get_x() + r.get_width() / 2, 0.02, f"{k:,}", ha="center", va="bottom", color=SURFACE, fontsize=9, fontweight="bold")
ax.set_title("Assignments by day 28: missing one is the strongest single warning sign")
ax.set_xlabel("Assignment status / average mark by day 28 (count of students inside each bar)")
ax.set_ylabel("Went on to fail or withdraw"); ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(lambda v, _: pct(v))
save(fig, "p3_first_assignment.png")

# 3. how early can we tell
wk = [int(k) for k in early]; auc = [early[k]["auc"] for k in early]
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(wk, auc, color=C1, lw=2, marker="o", ms=8, zorder=3, markeredgecolor=SURFACE, markeredgewidth=2)
ax.axvline(4, color=C2, lw=1.5, ls="--", zorder=1)
ax.text(4.3, 0.875, "week 4: the app's\ncheck-in point", color=TEXT, fontsize=10, va="top")
for w, a in zip(wk, auc):
    if w in (0, 4, 10, 20): ax.text(w, a - 0.018, f"{a:.2f}", ha="center", va="top", color=TEXT, fontsize=10)
ax.set_title("How early can we tell? Prediction quality by week")
ax.set_xlabel("Week of the course when the prediction is made"); ax.set_ylabel("AUC on the latest course run")
ax.set_ylim(0.6, 0.9); ax.set_xticks(wk)
save(fig, "p3_how_early.png")

# 4. model vs rule of thumb across 3 runs
runs = list(m["rolling"])
rule = [m["rolling"][r]["rule_precision"] for r in runs]
mod = [m["rolling"][r]["model_precision_same_share"] for r in runs]
x = np.arange(len(runs)); w = 0.36
fig, ax = plt.subplots(figsize=(8, 4.2))
names = {"2013J": "Oct 2013 run", "2014B": "Feb 2014 run", "2014J": "Oct 2014 run"}
for off, vals, col, lbl in [(-w / 2, rule, C2, "Rule: inactive 7+ days or missed work"), (w / 2, mod, C1, "Model")]:
    bb = ax.bar(x + off, vals, w - 0.03, color=col, label=lbl, zorder=2)
    for r, v in zip(bb, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.012, pct(v), ha="center", va="bottom", color=TEXT, fontsize=10)
ax.set_xticks(x, [names[r] for r in runs]); ax.grid(axis="x", visible=False)
ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(lambda v, _: pct(v))
ax.set_ylabel("Flagged students who did fail or withdraw")
ax.set_title("Flagging the same number of students, the model is right more often")
ax.legend(loc="upper left", ncol=2)
save(fig, "p3_model_vs_rule.png")

# 5. what moves the score
NAMES = {"assess_score": "Higher average mark", "assess_missed": "Missed assignments",
         "active_days": "More days online", "prior_quals": "Higher prior qualifications",
         "days_since_active": "Days since last online", "log_prestart": "Activity before the start",
         "credits": "Heavier study load", "prev_attempts": "Previous attempts"}
sw = {NAMES[k]: v for k, v in m["standardised_weights"].items() if k in NAMES}
s = pd.Series(sw).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.barh(s.index, s.values, color=[C1 if v > 0 else C2 for v in s.values], height=0.6, zorder=2)
for i, v in enumerate(s.values):
    ax.text(v + (0.015 if v > 0 else -0.015), i, f"{v:+.2f}", va="center", ha="left" if v > 0 else "right", color=TEXT, fontsize=10)
ax.axvline(0, color=MUTED, lw=1); ax.grid(axis="y", visible=False)
ax.set_xlim(-0.85, 0.75)
ax.set_title("What moves the risk score (violet raises it, cyan lowers it)")
ax.set_xlabel("Effect of a typical difference (standardised weight)")
save(fig, "p3_weights.png")

# 6. risk bands
bd = m["bands"]
fig, ax = plt.subplots(figsize=(8, 4.2))
labels = [f"{b}\n{bd[b]['share'] * 100:.0f}% of students" for b in bd]
bb = bars(ax, labels, [bd[b]["actual_at_risk"] for b in bd])
bb[0].set_color(C2)
ax.set_title("Risk bands on the latest course run: share that went on to fail or withdraw")
ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(lambda v, _: pct(v))
save(fig, "p3_risk_bands.png")

# 7. fairness check by gender and deprivation
fair = m["fairness"]
dg = fair["deprivation_groups"]
groups = [("Women", fair["gender"]["F"]), ("Men", fair["gender"]["M"]),
          ("Most deprived 20%", dg["most_deprived_20"]), ("Least deprived 20%", dg["least_deprived_20"])]
x = np.arange(len(groups)); w = 0.36
fig, ax = plt.subplots(figsize=(8, 4.2))
for off, key, col, lbl in [(-w / 2, "flagged_high", C1, "Flagged High risk"), (w / 2, "actual_at_risk", C2, "Actually failed or withdrew")]:
    vals = [g[1][key] for g in groups]
    bb = ax.bar(x + off, vals, w - 0.03, color=col, label=lbl, zorder=2)
    for r, v in zip(bb, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.012, pct(v), ha="center", va="bottom", color=TEXT, fontsize=10)
ax.set_xticks(x, [g[0] for g in groups]); ax.grid(axis="x", visible=False)
ax.set_ylim(0, 0.7); ax.yaxis.set_major_formatter(lambda v, _: pct(v))
ax.set_title("Fairness check: who gets flagged vs who is actually at risk")
ax.legend(loc="upper right", ncol=2)
save(fig, "p3_fairness.png")
print(sorted(p.name for p in FIG.glob("*.png")))
