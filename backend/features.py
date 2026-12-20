"""Reconstruction v1, not the author's pipeline. All windows are left closed, right open."""

import numpy as np, pandas as pd
from .data import D
from .reference import target

REQ = [
    "client",
    "make",
    "model",
    "monthly_income_amt",
    "round_age",
    "avg_transactions_count",
    "gender_cd",
    "subscription_flg",
    "source_origin_nm",
]


def build(ds):
    if hasattr(ds, "features"):
        return ds.features
    x = ds.x
    if not x.created.is_monotonic_increasing:
        raise ValueError("Нужна сортировка по моменту подачи.")
    f = pd.DataFrame(index=x.index)
    for src, dst in [
        ("make", "order_make_code"),
        ("model", "order_model_code"),
        ("gender_cd", "gender_cd"),
        ("subscription_flg", "subscription_flg"),
        ("source_origin_nm", "source_origin_nm"),
    ]:
        f[dst] = x[src].fillna("MISSING").astype(str) if src in x else "MISSING"
    for k in ["monthly_income_amt", "round_age", "avg_transactions_count"]:
        f[k] = pd.to_numeric(x.get(k, np.nan), errors="coerce")
    f["income_missing"] = f.monthly_income_amt.isna().astype(int)
    income = f.monthly_income_amt.fillna(-1)
    tx = f.avg_transactions_count.fillna(-1)
    f["is_zero_income"] = (income == 0).astype(int)
    f["income_log"] = np.log1p(income.clip(lower=0))
    f["is_zero_tx"] = (tx == 0).astype(int)
    f["tx_log"] = np.log1p(tx.clip(lower=0))
    f["income_per_tx"] = income / (1 + tx.clip(lower=0))
    f["tx_per_age"] = tx / f.round_age.clip(lower=1)
    f["has_make"] = x.make.notna().astype(int)
    f["has_model"] = x.model.notna().astype(int)
    f["is_haval"] = f.order_make_code.str.lower().eq("haval").astype(int)
    f["make_model"] = f.order_make_code + "_" + f.order_model_code
    f["sub_x_make"] = f.subscription_flg + "_" + f.order_make_code
    f["sub_x_has_make"] = f.subscription_flg + "_" + f.has_make.astype(str)
    h = f["created_hour"] = x.created.dt.hour
    f["created_dow"] = x.created.dt.weekday
    f["is_weekend"] = (f.created_dow >= 5).astype(int)
    f["is_working_hours"] = h.between(9, 18).astype(int)
    f["is_night_submit"] = ((h >= 22) | (h < 5)).astype(int)
    f["hour_sin"] = np.sin(h * 2 * np.pi / 24)
    f["hour_cos"] = np.cos(h * 2 * np.pi / 24)
    times = x.created.dt.normalize().to_numpy()
    end = np.searchsorted(times, times)
    idx = lambda k: np.searchsorted(times, times - np.timedelta64(k, "D"))
    for k in (7, 14):
        f[f"platform_load_{k}d"] = end - idx(k)
    f["load_ratio_7_to_14"] = 2 * f.platform_load_7d / (2 + f.platform_load_14d)
    total = end - idx(30)
    outcomes = target(x).to_numpy()
    for key in ["make", "model"]:
        vol = np.zeros(len(x))
        cr = np.full(len(x), np.nan)
        for a in f.groupby("order_" + key + "_code", sort=False).indices.values():
            ts = times[a]
            search = lambda n: ts.searchsorted(ts - np.timedelta64(n, "D"))
            vol[a] = search(0) - search(30)
            l, r = search(105), search(15)
            cy = np.r_[0, np.cumsum(outcomes[a])]
            cr[a] = np.divide(cy[r] - cy[l], r - l, out=np.zeros(len(a)), where=r > l)
        f[key + "_vol_30d"] = vol
        f[key + "_share_30d"] = vol / np.maximum(total, 1)
        f[key + "_past_cr_90d"] = cr
    # Strict predecessors: simultaneous applications never see each other.
    times = x.created.to_numpy()
    absent = x.make.isna().to_numpy()
    prev = np.full(len(x), -1)
    cnt = np.zeros(len(x), int)
    missing = cnt.copy()
    for a in x.groupby("client", sort=False).indices.values():
        if len(a) < 2:
            continue
        k = times[a].searchsorted(times[a])
        cnt[a] = k
        prev[a[k > 0]] = a[k[k > 0] - 1]
        missing[a] = np.r_[0, np.cumsum(absent[a])][k]
    p = x.reindex(prev).reset_index(drop=True)
    f["prior_orders_cnt"] = cnt
    f["client_prior_missing_cnt"] = missing
    f["days_since_prev_order"] = ((x.created - p.created) / D).fillna(-1)
    f["prev_canceled_before_t0"] = (p.cancel < x.created).astype(int)
    f["prev_completed_before_t0"] = (p.done < x.created).astype(int)
    f["days_since_prev_cancel"] = (
        (x.created - p.cancel.where(p.cancel < x.created)) / D
    ).fillna(-1)
    f["prev_lifetime_days"] = (
        (p.exit.where(p.exit < x.created) - p.created) / D
    ).fillna(-1)
    f["is_missing_to_make"] = ((cnt > 0) & p.make.isna() & x.make.notna()).astype(int)
    f["make_transition"] = (
        (p.make.fillna("MISSING") + "->" + f.order_make_code)
        .where(cnt > 0, "FIRST")
        .astype(str)
    )
    f.index = x.id
    ds.features = f
    return f


def baselines(ds):
    """Rule points learned from four binary attributes, logistic benchmark fit pre-June."""
    if hasattr(ds, "baselines"):
        return ds.baselines
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        has_sklearn = True
    except ImportError:
        has_sklearn = False

    f = build(ds)
    names = ["has_make", "has_model", "is_working_hours", "is_zero_tx"]
    v = f[names].astype(float)
    x = ds.x
    train = (x.created < pd.Timestamp("2026-06-01")).to_numpy()
    y = target(x).to_numpy()

    def design(z):
        return pd.concat(
            [
                z[
                    names
                    + [
                        "round_age",
                        "income_log",
                        "tx_log",
                        "is_night_submit",
                        "is_weekend",
                        "hour_cos",
                        "hour_sin",
                        "load_ratio_7_to_14",
                        "make_past_cr_90d",
                        "model_past_cr_90d",
                        "income_missing",
                    ]
                ].fillna(-1),
                pd.get_dummies(
                    z[["order_make_code", "gender_cd", "subscription_flg"]], dtype=float
                ),
            ],
            axis=1,
        )

    if not ds.info["reference"]:
        from .data import Dataset
        from .storage import ROOT
        import json

        src = Dataset(
            pd.read_parquet(ROOT / "bundle/history.parquet"),
            json.loads((ROOT / "bundle/info.json").read_text("utf8")),
        )
        baselines(src)
        weights, model, cols = src.fitted
    else:
        weights = {}
        for k in names:

            def odds(flag):
                u = y[train & (v[k].to_numpy() == flag)]
                return (u.sum() + 1) / (len(u) - u.sum() + 1)

            weights[k] = int(round(5 * np.log(odds(1) / odds(0))))
        features = design(f[train])
        cols = features.columns
        if has_sklearn:
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=1, max_iter=1000, random_state=19)
            ).fit(features, y[train])
        else:
            from scipy.optimize import minimize
            from scipy.special import expit

            X_tr = features.to_numpy(dtype=float)
            mu = X_tr.mean(axis=0)
            sd = np.where(X_tr.std(axis=0) > 0, X_tr.std(axis=0), 1.0)
            Xs = (X_tr - mu) / sd
            y_tr = y[train].astype(float)

            def loss_grad(w):
                z = Xs @ w[:-1] + w[-1]
                p = expit(z)
                nll = -np.sum(y_tr * np.log(np.clip(p, 1e-12, 1)) + (1 - y_tr) * np.log(np.clip(1 - p, 1e-12, 1)))
                reg = 0.5 * np.sum(w[:-1] ** 2)
                diff = p - y_tr
                g = np.empty_like(w)
                g[:-1] = Xs.T @ diff + w[:-1]
                g[-1] = np.sum(diff)
                return nll + reg, g

            res = minimize(loss_grad, np.zeros(Xs.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})

            class _ScipyLR:
                def __init__(self, w, mu, sd):
                    self.w, self.mu, self.sd = w, mu, sd
                def predict_proba(self, df):
                    p = expit(((df.to_numpy(dtype=float) - self.mu) / self.sd) @ self.w[:-1] + self.w[-1])
                    return np.column_stack([1 - p, p])

            model = _ScipyLR(res.x, mu, sd)
    ds.fitted = weights, model, cols
    score = v.dot(pd.Series(weights))
    lr = model.predict_proba(design(f).reindex(columns=cols, fill_value=0))[:, 1]
    ds.baselines = pd.DataFrame({"points": score, "lr": lr}, index=f.index)
    return ds.baselines
