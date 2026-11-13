"""First baseline: logistic regression on raw factors, label = sign of the full return,
sample weight = |return|. Predicts the full return (bets on market direction too)."""
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.method import Method


class LogRegV1(Method):
    target = "r"
    rule = "sign"

    def fit(self, train, feats):
        self.cols = [f for f in feats if not f.startswith("xs_")]
        d = train.dropna(subset=["r"])
        d = d[d["r"] != 0]
        w = d["r"].abs().to_numpy()
        self.m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               LogisticRegression(C=0.01, max_iter=2000))
        self.m.fit(d[self.cols], (d["r"] > 0).astype(int),
                   logisticregression__sample_weight=w / w.mean())
        return self

    def predict(self, test, feats):
        return self.m.predict_proba(test[self.cols])[:, 1] - 0.5


VARIANTS = {"logreg_v1": LogRegV1}
