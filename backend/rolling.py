"""Daily rolling origins, observations strictly before 00:00. No model training."""

import numpy as np, pandas as pd, json
from .analytics import D, FLOW, panels, day
from .forecast import classic, due_counts
from .chronos import chronos
from .reference import START, END, OUT

TARGETS = FLOW + ["total", "fresh"]
HORIZONS = [1, 3, 7, 14, 30]
VAL = pd.Timestamp("2026-04-01")
CUT = pd.Timestamp("2026-06-01")
LABEL = {
    "last": "M0 · последний период",
    "season": "M1 · сезонный",
    "avg7": "M2 · 7 дней",
    "avg28": "M2 · 28 дней",
    "holt": "M3 · Хольт и Уинтерс",
    "weekday4": "M4 · четыре недели",
    "balance14": "M4 · возраст 14",
    "balance56": "M4 · возраст 56",
    "due": "M4 · ночной срок",
    "no_rule": "Контроль без срока",
    "identity": "Баланс средних",
    "chronos": "M5 · Chronos",
    "hybrid": "M6 · гибридный баланс",
    "correct": "M7 · ошибки",
    "blend": "M8 · ансамбль",
}


def holt(s, h):
    # Causal damped Holt-Winters with fixed coefficients, no OOT fit.
    v = np.asarray(s, float)
    z = np.full((len(v), h), np.nan)
    phi = 0.9
    if len(v) < 15:
        return z
    level = v[8:15].mean()
    slope = 0.0
    season = v[8:15] - level
    j = np.arange(h)
    trend = np.cumsum(phi ** (j + 1))
    for i in range(14, len(v)):
        if i > 14:
            k = (i - 1) % 7
            old = level
            level = 0.25 * (v[i] - season[k]) + 0.75 * (old + phi * slope)
            slope = 0.02 * (level - old) + 0.98 * phi * slope
            season[k] = 0.1 * (v[i] - level) + 0.9 * season[k]
        z[i] = np.maximum(0, level + slope * trend + season[(i + j) % 7])
    return z


def infer(series, indices, h):
    # Vectorized batches of 128-day contexts, no padding with future data.
    a = np.asarray(series, dtype="float32")
    windows = a[indices[:, None] + np.arange(-127, 1)]
    if not np.isfinite(windows).all():
        raise ValueError("Для расчёта нужен более длинный ряд.")
    return chronos.batch(windows, h)


def base_name(k):
    return "due" if k == "night" else "weekday4" if k in FLOW else "balance56"


def daily(ds, g, origins, h=30):
    a, m = panels(ds, g)
    ix = a.index.get_indexer(origins)
    if (ix < 128).any():
        raise ValueError("Нужно 128 дней наблюдений.")
    paths = {}
    direct = {}
    for k in TARGETS:
        raw = infer(a[k], ix, h)
        direct[k] = np.maximum(0, raw)
    # Daily cause-specific exits of old stock, estimated only from prior risk days.
    old = ds.subset(g)
    old = old[(old.age >= 335) & ~old.night]
    by = (
        old.exit.dt.normalize()
        .value_counts()
        .reindex(a.index - D, fill_value=0)
        .to_numpy()
    )
    exposure = pd.Series(m[:, 335:].sum(axis=1)).shift().rolling(90).sum()
    hazard = (
        (pd.Series(by).rolling(90).sum() / exposure.replace(0, np.nan))
        .fillna(0)
        .clip(0, 1)
        .to_numpy()[ix]
    )
    due = np.stack([due_counts(ds, g, j)[ix] for j in range(1, h + 1)], axis=1)
    mandatory = np.diff(due, axis=1, prepend=0) * (1 - hazard[:, None]) ** np.arange(h)
    curr = a.total.to_numpy()[ix].astype(float)
    pred = {k: np.zeros((len(ix), h)) for k in TARGETS}
    for j in range(h):
        incoming = direct["incoming"][:, j, 1]
        can = direct["ordinary"][:, j, 1]
        done = direct["done"][:, j, 1]
        r = np.minimum(mandatory[:, j], curr)
        pool = curr + incoming - r
        # Leave the expected future regulatory cohort intact. Other outcomes are disjoint.
        avail = np.maximum(0, pool - np.minimum(pool, mandatory[:, j + 1 :].sum(1)))
        factor = np.minimum(1, avail / np.maximum(1e-12, can + done))
        pred["incoming"][:, j] = incoming
        pred["night"][:, j] = r
        pred["done"][:, j] = done * factor
        pred["ordinary"][:, j] = can * factor
        curr = np.maximum(0, pool - (can + done) * factor)
        pred["total"][:, j] = curr
        # New survivors by age at target, plus survivors from the initial cohort.
        f = np.zeros(len(ix))
        for lag in range(min(14, j + 1)):
            num = pd.Series(m[:, lag]).rolling(56).sum().to_numpy()[ix]
            den = a.incoming.shift(lag).rolling(56).sum().to_numpy()[ix]
            f += direct["incoming"][:, j - lag, 1] * np.minimum(
                1, num / np.maximum(1, den)
            )
        if j < 13:
            total = m[:, : 13 - j].sum(1)
            bot = pd.Series(total).shift(j + 1).rolling(56).sum().to_numpy()[ix]
            top = pd.Series(m[:, j + 1 : 14].sum(1)).rolling(56).sum().to_numpy()[ix]
            f += total[ix] * np.minimum(1, top / np.maximum(1, bot))
        pred["fresh"][:, j] = np.minimum(curr, f)
    return direct, pred


def flowpaths(ds, g, origins, h, neural=True):
    from .forecast import flow_daily

    a, _ = panels(ds, g)
    u = a.incoming
    ix = a.index.get_indexer(origins)
    out = {
        k: np.stack([s.to_numpy()[ix] for s in flow_daily(u, h, k)], axis=1)
        for k in ["last", "avg7", "avg28", "season", "weekday4"]
    }
    out["holt"] = holt(u, h)[ix]
    if neural:
        out["chronos"] = infer(u, ix, h)[:, :, 1].clip(min=0)
        # One-day-ahead residual series, available after the preceding day closes.
        err = u - flow_daily(u, 1, "weekday4")[0].shift()
        out["correct"] = (out["weekday4"] + infer(err, ix, h)[:, :, 1]).clip(min=0)
    return out


def assess(v):
    e = v.pred - v.fact
    d = v.fact.sum()

    def pin(z, q):
        return np.maximum((v.fact - z) * q, (v.fact - z) * (q - 1)).mean()

    valid = v.low.notna()
    emp = ((v.low <= v.fact) & (v.fact <= v.high))[valid]
    return dict(
        n=len(v),
        mae=e.abs().mean(),
        rmse=np.sqrt((e**2).mean()),
        bias=e.mean(),
        wape=e.abs().sum() / d if d else np.nan,
        mase=(e.abs() / v.scale.replace(0, np.nan)).mean(),
        coverage=emp.mean(),
        intervals=int(valid.sum()),
        pin10=pin(v.low, 0.1),
        pin50=pin(v.pred, 0.5),
        pin90=pin(v.high, 0.9),
    )


def measure(ds, neural=True):
    a, _ = panels(ds, "*")
    origins = a.index[216:]
    ix = a.index.get_indexer(origins)
    if neural:
        direct, pred = daily(ds, "*", origins)
    rows = []
    params = {}
    metrics = []
    plans = []
    for h in HORIZONS:
        for name in TARGETS:
            y, options = classic(ds, "*", h, name)
            mat = holt(a[name], h)
            options["holt"] = pd.Series(
                mat.sum(1) if name in FLOW else mat[:, -1], index=a.index
            )
            truth = y.loc[origins].to_numpy()
            scale = y.shift(h).diff(7).abs().expanding().mean().loc[origins].to_numpy()
            p = {k: v.loc[origins].to_numpy() for k, v in options.items()}
            val = (origins >= VAL) & (origins + h * D <= CUT)
            choose = (origins >= CUT) & (origins + h * D <= START)
            valid = lambda q: np.abs(q[val] - truth[val]).mean()
            loss = lambda k: np.abs(p[k][choose] - truth[choose]).mean()
            classical = min(
                [k for k in p if k not in ("identity", "no_rule")], key=loss
            )
            nonml = list(p)
            basis = base_name(name)
            b = p[basis]
            alpha = None
            if neural:
                d = direct[name][:, :h, 1]
                p["chronos"] = d.sum(1) if name in FLOW else d[:, -1]
                if name in ("total", "fresh", "night", "ordinary", "done"):
                    z = pred[name][:, :h]
                    p["hybrid"] = z.sum(1) if name in FLOW else z[:, -1]
                if name == "incoming":
                    paths = flowpaths(ds, "*", origins, h)
                    p["correct"] = paths["correct"].sum(1)
                else:
                    err = (y - options[basis]).shift(h)
                    p["correct"] = np.maximum(0, b + infer(err, ix, h)[:, -1, 1])
                alpha = float(
                    min(
                        np.arange(0, 1.01, 0.05),
                        key=lambda w: valid(w * b + (1 - w) * p["chronos"]),
                    )
                )
                p["blend"] = alpha * b + (1 - alpha) * p["chronos"]
                # Blended forecasts for dates before calibration are not made available.
            pk = f"{name}_{h}"
            params[pk] = dict(
                base=basis,
                alpha=alpha,
                classic=classical,
                winner=min(
                    [k for k in p if k not in ("identity", "no_rule")], key=loss
                ),
            )
            if name == "incoming" and h == 7:
                paths = flowpaths(ds, "*", origins, 7, neural)
                if neural:
                    paths["blend"] = (
                        alpha * paths["weekday4"] + (1 - alpha) * paths["chronos"]
                    )
                # Forecast shape, rather than weekly total, allocates a fixed weekly budget.
                daily_truth = np.stack(
                    [a.incoming.shift(-j).loc[origins].to_numpy() for j in range(1, 8)],
                    axis=1,
                )
                sel = choose & (origins.weekday == 0)
                losses = {
                    k: float(abs(z[sel] - daily_truth[sel]).mean())
                    for k, z in paths.items()
                }
                candidates = [
                    k
                    for k in ["blend", "correct"]
                    if k in losses and (k != "blend" or alpha < 1)
                ]
                params["planning"] = dict(
                    classic=min([k for k in paths if k in nonml], key=losses.get),
                    hybrid=min(candidates, key=losses.get) if candidates else None,
                    validation_mae=losses,
                )
                for k, v in paths.items():
                    for i, t in enumerate(origins):
                        if t >= START:
                            plans.append([day(t), k, *v[i]])
            for key, values in p.items():
                # Aggregate quantiles use past errors for the same aggregate, never a sum of marginal quantiles.
                err = (
                    pd.Series(truth - values)
                    .where(
                        (origins >= CUT)
                        if key == "blend"
                        else np.ones(len(origins), bool)
                    )
                    .shift(h)
                    .rolling(56, min_periods=28)
                )
                lo = np.maximum(0, values + err.quantile(0.1).to_numpy())
                hi = np.maximum(lo, values + err.quantile(0.9).to_numpy())
                if key == "chronos" and (name not in FLOW or h == 1):
                    lo, hi = direct[name][:, h - 1, 0], direct[name][:, h - 1, 2]
                v = pd.DataFrame(
                    dict(
                        origin=origins,
                        until=origins + h * D,
                        h=h,
                        target=name,
                        model=key,
                        fact=truth,
                        pred=values,
                        error=values - truth,
                        low=lo,
                        high=hi,
                        scale=scale,
                    )
                )
                for k, mask in [
                    ("validation", choose),
                    ("test", origins >= START),
                    ("oot", (origins >= START) & (origins + h * D <= END)),
                    ("weeks", (origins >= START) & (origins.weekday == 0)),
                ]:
                    sub = v.loc[mask & np.isfinite(truth)]
                    if len(sub):
                        metrics.append(
                            dict(stage=k, target=name, h=h, method=key, **assess(sub))
                        )
                rows.append(v[origins >= (CUT if key == "blend" else VAL)])
        print("Horizon", h, flush=True)
    hist = pd.concat(rows, ignore_index=True)
    hist.to_parquet(OUT / "forecast.parquet", index=False)
    pd.DataFrame(metrics).to_csv(OUT / "forecast_metrics.csv", index=False)
    pd.DataFrame(plans, columns=["origin", "method", *list("1234567")]).to_csv(
        OUT / "plans.csv", index=False
    )
    (OUT / "choices.json").write_text(
        json.dumps(params, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(params["planning"])


if __name__ == "__main__":
    from .data import get

    measure(get())
