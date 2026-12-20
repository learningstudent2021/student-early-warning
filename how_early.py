"""How early can we tell? Test AUC (latest run) for the same model built at different cut-off days."""
from pathlib import Path
import json
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from features import build
from train import Features, TEST_RUN

ROOT = Path(__file__).resolve().parents[1]
res = {}
for week in [0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20]:
    df = build(week * 7)
    tr, te = df[df.code_presentation != TEST_RUN], df[df.code_presentation == TEST_RUN]
    F = Features(tr)
    A, B = F(tr), F(te)
    s = StandardScaler().fit(A)
    p = LogisticRegression(max_iter=3000).fit(s.transform(A), tr.at_risk).predict_proba(s.transform(B))[:, 1]
    res[week] = {"auc": round(roc_auc_score(te.at_risk, p), 3), "students_still_enrolled": len(te),
                 "at_risk_rate": round(te.at_risk.mean(), 3)}
    print(week, res[week])
(ROOT / "reports" / "how_early.json").write_text(json.dumps(res, indent=1))
