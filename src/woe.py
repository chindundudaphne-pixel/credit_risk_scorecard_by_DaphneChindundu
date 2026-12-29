import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class WoETransformer(TransformerMixin, BaseEstimator):
    """
    Bin each column, replace bins with Weight of Evidence, and keep
    columns with IV of at least min_iv. Missing values get their own bin.
    WoE = ln(share of goods / share of bads). Learned in fit() only.
    """
    def __init__(self, n_bins=10, min_freq=0.01, min_iv=0.02):
        self.n_bins = n_bins
        self.min_freq = min_freq
        self.min_iv = min_iv

    def _bin(self, col, s):
        if col in self.edges_:
            b = pd.cut(s, self.edges_[col]).astype(object)
        else:
            b = s.astype(object).where(s.isin(self.keep_[col]), "Other")
        return b.where(s.notna(), "Missing").astype(str)

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.edges_, self.keep_, self.woe_, iv = {}, {}, {}, {}
        for col in X.columns:
            s = X[col]
            if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
                q = np.unique(s.dropna().quantile(np.linspace(0, 1, self.n_bins + 1)))
                cuts = q[1:-1] if len(q) > 2 else [s.median()]
                self.edges_[col] = [-np.inf, *cuts, np.inf]
            else:
                freq = s.value_counts(normalize=True)
                self.keep_[col] = freq[freq >= self.min_freq].index

            t = y.groupby(self._bin(col, s)).agg(["sum", "count"])
            bad = t["sum"] + 0.5
            good = t["count"] - t["sum"] + 0.5
            pg, pb = good / good.sum(), bad / bad.sum()
            woe = np.log(pg / pb)
            self.woe_[col] = woe.to_dict()
            iv[col] = ((pg - pb) * woe).sum()

        self.iv_ = pd.Series(iv).sort_values(ascending=False)
        self.cols_ = self.iv_[self.iv_ >= self.min_iv].index.tolist()
        return self

    def transform(self, X):
        return pd.DataFrame(
            {c: self._bin(c, X[c]).map(self.woe_[c]).fillna(0) for c in self.cols_},
            index=X.index)

model = Pipeline([("woe", WoETransformer(min_iv=0)),
                  ("model", LogisticRegression(max_iter=1000))])
model.fit(X_train[final_cols], y_train)

joblib.dump({"model": model, "features": final_cols,
             "threshold": 0.1493, "factor": factor, "offset": offset},
            "scorecard.joblib")
