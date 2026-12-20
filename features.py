"""Build one row per student-module enrolment using only what is known by a cut-off day.

Default cut-off is day 28 (end of week 4). Raw OULAD files go in data/raw/ (see README).
Output: data/features_week4.csv.gz
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CUTOFF = 28          # day 28 = end of week 4 (day 0 is the module start)
KEY = ["code_module", "code_presentation", "id_student"]


def read(name, **kw):
    return pd.read_csv(RAW / name, na_values="?", **kw)


def build(CUTOFF=CUTOFF):
    info = read("studentInfo.csv")
    reg = read("studentRegistration.csv")
    df = info.merge(reg, on=KEY, how="left")

    # Only students still enrolled at day 28: those who left earlier are no longer "at risk", they are gone.
    df = df[~(df.date_unregistration < CUTOFF)].copy()
    df["at_risk"] = df.final_result.isin(["Fail", "Withdrawn"]).astype(int)
    df["days_registered_early"] = (-df.date_registration).clip(lower=0).fillna(0)

    # ---- online learning activity (VLE clicks) up to day 27 ----
    vle_meta = read("vle.csv", usecols=["id_site", "activity_type"])
    cols = KEY + ["id_site", "date", "sum_click"]
    clicks = pd.read_csv(RAW / "studentVle.csv", usecols=cols, engine="pyarrow")
    clicks = clicks[clicks.date < CUTOFF].merge(vle_meta, on="id_site", how="left")
    clicks["week"] = np.where(clicks.date < 0, 0, clicks.date // 7 + 1)   # 0 = before the start

    g = clicks.groupby(KEY)
    act = pd.DataFrame({
        "clicks_total": g.sum_click.sum(),
        "clicks_prestart": clicks[clicks.week == 0].groupby(KEY).sum_click.sum(),
        "active_days": clicks[clicks.date >= 0].groupby(KEY).date.nunique(),
        "last_active_day": g.date.max(),
        "activity_types": g.activity_type.nunique(),
        "forum_clicks": clicks[clicks.activity_type == "forumng"].groupby(KEY).sum_click.sum(),
        "quiz_clicks": clicks[clicks.activity_type == "quiz"].groupby(KEY).sum_click.sum(),
    })
    wk = clicks[clicks.week > 0].pivot_table(index=KEY, columns="week", values="sum_click", aggfunc="sum")
    wk.columns = [f"clicks_w{int(c)}" for c in wk.columns]
    act = act.join(wk)
    for w in range(1, 5):
        if f"clicks_w{w}" not in act:
            act[f"clicks_w{w}"] = 0.0
    df = df.merge(act.reset_index(), on=KEY, how="left")
    zero_fill = [c for c in act.columns if c != "last_active_day"]
    df[zero_fill] = df[zero_fill].fillna(0)
    df["days_since_active"] = (CUTOFF - df.last_active_day).fillna(CUTOFF + 7).clip(lower=0)
    df = df.drop(columns="last_active_day")

    # ---- assessments due by day 27 ----
    asm = read("assessments.csv")
    asm = asm[asm.assessment_type != "Exam"]
    sub = read("studentAssessment.csv")
    sub = sub[sub.is_banked == 0].merge(asm[["id_assessment", "code_module", "code_presentation", "date"]],
                                         on="id_assessment")
    by_cut = sub[sub.date_submitted < CUTOFF]
    a = by_cut.groupby(KEY).agg(assess_submitted=("score", "size"), assess_avg_score=("score", "mean"))
    df = df.merge(a.reset_index(), on=KEY, how="left")
    df["assess_submitted"] = df.assess_submitted.fillna(0)

    due = asm[asm.date < CUTOFF].groupby(["code_module", "code_presentation"]).size().rename("assess_due")
    df = df.merge(due.reset_index(), on=["code_module", "code_presentation"], how="left")
    df["assess_due"] = df.assess_due.fillna(0)
    sub_due = sub[(sub.date < CUTOFF) & (sub.date_submitted < CUTOFF)].groupby(KEY).size().rename("due_done")
    df = df.merge(sub_due.reset_index(), on=KEY, how="left")
    df["assess_missed"] = (df.assess_due - df.due_done.fillna(0)).clip(lower=0)
    df = df.drop(columns="due_done")

    df["cutoff_day"] = CUTOFF
    return df


def main():
    df = build()
    out = ROOT / "data" / "features_week4.csv.gz"
    df.to_csv(out, index=False)
    print(df.shape, "->", out)
    print(df.at_risk.mean().round(3), df.groupby("code_presentation").at_risk.mean().round(3).to_dict())


if __name__ == "__main__":
    main()
