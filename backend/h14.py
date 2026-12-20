"""Frozen classifiers. Approximate feature contract, explicit Platt fit on pre-test only."""

import json, threading, importlib.util
import numpy as np, pandas as pd
from fastapi import HTTPException
from scipy.special import expit
from scipy.stats import spearmanr
from . import storage as st
from .features import build, REQ
from .reference import target, linked, metrics, OUT
from .data import Dataset


class H14:
    def __init__(self, tr):
        self.track = tr
        self.root = st.ROOT / "models/catboost"
        self.path = self.root / f"catboost_h14_track{tr}.cbm"
        self.model = None
        self.error = None
        self.lock = threading.RLock()

    def get_model_info(self, ds=None):
        missing = [] if ds is None else [k for k in REQ if k not in ds.info["fields"]]
        ok = self.path.exists() and importlib.util.find_spec("catboost") is not None
        return dict(
            name="Track "
            + self.track
            + (
                " · основной, Platt" if self.track == "A" else " · диагностический, Raw"
            ),
            loaded=self.model is not None,
            version="H14 · восстановление 1",
            until="2026-07-20",
            inputs=REQ,
            available=bool(ok and not self.error and not missing),
            error=self.error
            or (
                "Не хватает полей " + ", ".join(missing)
                if missing
                else None
                if ok
                else "Установите CatBoost и проверьте CBM."
            ),
            calibration=("Raw" if self.track == "B" else "Platt · повторная оценка"),
            verified=False,
        )

    def is_available(self, ds=None):
        return self.get_model_info(ds)["available"]

    def load_model(self):
        with self.lock:
            if not self.model:
                try:
                    from catboost import CatBoostClassifier

                    m = CatBoostClassifier()
                    m.load_model(str(self.path))
                    if list(m.classes_) != [0, 1]:
                        raise ValueError()
                    self.model = m
                except Exception as e:
                    self.error = "Не удалось открыть CatBoost H14. " + type(e).__name__
                    raise HTTPException(409, self.error) from e
            return self.model

    def prepare_features(self, ds, x):
        if not self.is_available(ds):
            raise HTTPException(409, self.get_model_info(ds)["error"])
        m = self.load_model()
        f = build(ds)
        missing = set(m.feature_names_) - set(f.columns)
        if missing:
            raise ValueError("Нет признаков " + str(missing))
        z = f.loc[x.id, m.feature_names_].copy()
        for i, k in enumerate(z):
            if i in m.get_cat_feature_indices():
                z[k] = z[k].fillna("MISSING").astype(str)
            else:
                z[k] = pd.to_numeric(z[k], errors="raise").astype(float)
        return z

    def predict_proba(self, f):
        return self.load_model().predict_proba(f, thread_count=2)[:, 1]

    def raw(self, ds, x):
        return self.load_model().predict(
            self.prepare_features(ds, x),
            prediction_type="RawFormulaVal",
            thread_count=2,
        )

    def parameters(self, ds, refit=False):
        path = self.root / "calibration.json"
        if path.exists() and not refit:
            return json.loads(path.read_text("utf8"))[self.track]
        if not ds.info["reference"]:
            ds = Dataset(
                pd.read_parquet(st.ROOT / "bundle/history.parquet"),
                json.loads((st.ROOT / "bundle/info.json").read_text("utf8")),
            )
        q = ds.x[ds.x.created.between("2026-07-05", "2026-07-20", inclusive="left")]
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(C=1, max_iter=1000).fit(
            self.raw(ds, q).reshape(-1, 1), target(q)
        )
        return dict(
            a=float(model.coef_[0, 0]),
            b=float(model.intercept_[0]),
            n=len(q),
            start="2026-07-05",
            end_exclusive="2026-07-20",
            input="logit",
        )

    def score_applications(self, ds, x):
        if not len(x):
            return {}
        r = self.raw(ds, x)
        if self.track == "A":
            c = self.parameters(ds)
            r = c["a"] * r + c["b"]
        return dict(zip(x.id, expit(r).tolist()))

    def rank_applications(self, ds, x):
        return sorted(self.score_applications(ds, x).items(), key=lambda it: -it[1])

    def explain_prediction(self, ds, x):
        from catboost import Pool

        f = self.prepare_features(ds, x)
        v = self.model.get_feature_importance(
            Pool(f, cat_features=self.model.get_cat_feature_indices()),
            type="ShapValues",
            thread_count=2,
        )[0]
        if self.track == "A":
            par = self.parameters(ds)
            v = v * par["a"]
            v[-1] += par["b"]
        return dict(
            base=float(v[-1]),
            contributions=dict(
                sorted(zip(f.columns, v[:-1].tolist()), key=lambda a: -abs(a[1]))
            ),
        )


adapters = {tr: H14(tr) for tr in "AB"}


def audit(ds):
    q = linked(ds)
    x = ds.x[ds.x.id.isin(q.index)]
    pars = {}
    rows = []
    schema = {}
    cmp = []
    for tr, c in adapters.items():
        m = c.load_model()
        schema[tr] = dict(
            features=m.feature_names_,
            categorical=[m.feature_names_[i] for i in m.get_cat_feature_indices()],
            scale_bias=m.get_scale_and_bias(),
            trees=m.tree_count_,
        )
        pars[tr] = p = c.parameters(ds, refit=True)
        r = c.raw(ds, x)
        for mode, v in [("Raw", expit(r)), ("Platt", expit(r * p["a"] + p["b"]))]:
            ref = q.loc[x.id, tr].to_numpy()
            rows.append(
                dict(
                    track=tr,
                    mode=mode,
                    **metrics(target(x), v),
                    mae=np.mean(np.abs(ref - v)),
                    max_error=np.max(np.abs(ref - v)),
                    within_rounding=np.mean(abs(ref - v) <= 0.000050001),
                    rho=spearmanr(ref, v).statistic,
                )
            )
            a = pd.DataFrame(dict(date=x.created.dt.floor("D"), score=v, y=target(x)))
            for k in [18, 24, 32]:
                cmp.append(
                    dict(
                        track=tr,
                        mode=mode,
                        cap=k,
                        hits=int(
                            a.sort_values("score", ascending=False, kind="stable")
                            .groupby("date")
                            .head(k)
                            .y.sum()
                        ),
                    )
                )
    (c.root / "calibration.json").write_text(json.dumps(pars, indent=2))
    (c.root / "schema.json").write_text(json.dumps(schema, indent=2))
    pd.DataFrame(rows).to_csv(OUT / "live_comparison.csv", index=False)
    pd.DataFrame(cmp).to_csv(OUT / "live_batch.csv", index=False)
    print(pd.DataFrame(rows).round(5).to_string(index=False))


if __name__ == "__main__":
    from .data import get

    audit(get())
