"""Week-4 early-warning model for Open University students.

Train on the 2013B, 2013J and 2014B course runs; test on the latest run (2014J), as if the model
had been built before that run started. Writes reports/metrics.json and app/model.json.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
TEST_RUN = "2014J"
EDU = {"No Formal quals": 0, "Lower Than A Level": 1, "A Level or Equivalent": 2,
       "HE Qualification": 3, "Post Graduate Qualification": 4}
BANDS = [(0.0, 0.35, "Low"), (0.35, 0.6, "Medium"), (0.6, 1.01, "High")]


class Features:
    """Turns the raw week-4 table into model inputs. Fitted on training rows only."""

    def __init__(self, train):
        self.modules = sorted(train.code_module.unique())
        self.score_fill = float(train.assess_avg_score.median())

    def __call__(self, d):
        o = pd.DataFrame(index=d.index)
        # eight things a tutor can see by the end of week 4
        o["active_days"] = d.active_days                       # days with any online activity, weeks 1-4
        o["days_since_active"] = d.days_since_active           # days since last online activity
        o["log_prestart"] = np.log1p(d.clicks_prestart)        # clicks before the module started
        o["assess_missed"] = d.assess_missed                   # assignments due by day 28 not handed in
        o["assess_score"] = d.assess_avg_score.fillna(self.score_fill) / 100   # average mark so far
        o["prior_quals"] = d.highest_education.map(EDU).fillna(1)
        o["prev_attempts"] = d.num_of_prev_attempts.clip(upper=3)
        o["credits"] = d.studied_credits.clip(upper=180) / 60   # study load, in 60-credit units
        for m in self.modules[1:]:
            o[f"module_{m}"] = (d.code_module == m).astype(int)
        return o


def top_share(p, y, share=0.2):
    k = int(len(p) * share)
    idx = np.argsort(-p)[:k]
    return float(y[idx].sum() / y.sum()), float(y[idx].mean())


def band(p):
    return pd.cut(p, [b[0] for b in BANDS] + [1.01], labels=[b[2] for b in BANDS], right=False)


def main():
    df = pd.read_csv(ROOT / "data" / "features_week4.csv.gz")
    train, test = df[df.code_presentation != TEST_RUN].copy(), df[df.code_presentation == TEST_RUN].copy()
    F = Features(train)
    Xtr, Xte = F(train), F(test)
    ytr, yte = train.at_risk.values, test.at_risk.values

    out = {"rows": {"train": len(train), "test": len(test)},
           "at_risk_rate": {"train": round(ytr.mean(), 3), "test": round(yte.mean(), 3)}, "models": {}}

    rule = ((test.days_since_active > 7) | (test.assess_missed > 0)).values
    out["models"]["Rule of thumb"] = {
        "flagged_share": round(rule.mean(), 3), "precision": round(yte[rule].mean(), 3),
        "catch_rate": round(yte[rule].sum() / yte.sum(), 3)}

    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=3000).fit(sc.transform(Xtr), ytr)
    rf = RandomForestClassifier(400, min_samples_leaf=20, n_jobs=-1, random_state=1).fit(Xtr, ytr)
    gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                        min_samples_leaf=50, random_state=1).fit(Xtr, ytr)
    probs = {"Logistic regression": lr.predict_proba(sc.transform(Xte))[:, 1],
             "Random forest": rf.predict_proba(Xte)[:, 1],
             "Gradient boosting": gb.predict_proba(Xte)[:, 1]}
    for name, p in probs.items():
        catch, prec = top_share(p, yte)
        out["models"][name] = {"auc": round(roc_auc_score(yte, p), 3), "pr_auc": round(average_precision_score(yte, p), 3),
                               "top20_catch_rate": round(catch, 3), "top20_precision": round(prec, 3)}

    p = probs["Logistic regression"]
    test["p"], test["band"] = p, band(p)
    out["chosen"] = "Logistic regression"
    out["bands"] = {b: {"students": int((test.band == b).sum()), "share": round((test.band == b).mean(), 3),
                        "actual_at_risk": round(test.loc[test.band == b, "at_risk"].mean(), 3)} for _, _, b in BANDS}
    out["per_module_auc"] = {m: round(roc_auc_score(g.at_risk, g.p), 3) for m, g in test.groupby("code_module")}
    out["by_outcome_mean_score"] = test.groupby("final_result").p.mean().round(3).to_dict()

    # fairness check: groups the model never sees
    test["flag"] = test.band == "High"
    fair = {}
    for col in ["gender", "disability", "imd_band", "age_band"]:
        g = test.groupby(col)
        fair[col] = {str(k): {"students": int(len(v)), "flagged_high": round(v.flag.mean(), 3),
                              "actual_at_risk": round(v.at_risk.mean(), 3),
                              "precision_when_flagged": round(v.loc[v.flag, "at_risk"].mean(), 3) if v.flag.any() else None}
                     for k, v in g}
    for name, bands in [("most_deprived_20", ["0-10%", "10-20"]), ("least_deprived_20", ["80-90%", "90-100%"])]:
        v = test[test.imd_band.isin(bands)]
        fair.setdefault("deprivation_groups", {})[name] = {
            "students": int(len(v)), "flagged_high": round(v.flag.mean(), 3), "actual_at_risk": round(v.at_risk.mean(), 3)}
    out["fairness"] = fair

    # rolling check: for each run, train only on the runs before it
    rolling = {}
    for run in ["2013J", "2014B", "2014J"]:
        tr_, te_ = df[df.code_presentation < run], df[df.code_presentation == run]
        F_ = Features(tr_)
        A, B, y = F_(tr_), F_(te_), te_.at_risk.values
        s_ = StandardScaler().fit(A)
        p_ = LogisticRegression(max_iter=3000).fit(s_.transform(A), tr_.at_risk).predict_proba(s_.transform(B))[:, 1]
        r_ = ((te_.days_since_active > 7) | (te_.assess_missed > 0)).values
        k = r_.mean()
        idx = np.argsort(-p_)[:int(len(p_) * k)]
        rolling[run] = {"students": len(te_), "auc": round(roc_auc_score(y, p_), 3), "flagged_share": round(k, 3),
                        "rule_precision": round(y[r_].mean(), 3), "model_precision_same_share": round(y[idx].mean(), 3),
                        "rule_catch": round(y[r_].sum() / y.sum(), 3), "model_catch_same_share": round(y[idx].sum() / y.sum(), 3)}
    out["rolling"] = rolling

    coefs = dict(zip(Xtr.columns, lr.coef_[0] / sc.scale_))
    out["standardised_weights"] = {c: round(w, 3) for c, w in zip(Xtr.columns, lr.coef_[0])}

    # export for the in-browser app (raw-scale weights so the page needs no scaler)
    intercept = float(lr.intercept_[0] - np.sum(lr.coef_[0] * sc.mean_ / sc.scale_))
    model = {"intercept": round(intercept, 6), "weights": {c: round(float(w), 6) for c, w in coefs.items()},
             "score_fill": F.score_fill, "edu_levels": EDU,
             "mean": {c: round(float(v), 6) for c, v in Xtr.mean().items()},
             "modules": F.modules, "bands": BANDS, "rolling": out["rolling"], "test_auc": out["models"]["Logistic regression"]["auc"]}
    (ROOT / "app").mkdir(exist_ok=True)
    (ROOT / "app" / "model.json").write_text(json.dumps(model, indent=1))
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ["models", "bands", "per_module_auc"]}, indent=1))

    # sanity: the exported raw-scale model reproduces sklearn's scores
    z = model["intercept"] + sum(Xte[c] * w for c, w in model["weights"].items())
    assert np.allclose(1 / (1 + np.exp(-z)), p, atol=1e-4)


if __name__ == "__main__":
    main()
