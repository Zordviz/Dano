from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .analytics import EDGES, FLOW, LABELS, TAGS, D, day, np, open_at, panels, pd, point
from .chronos import chronos
from .planning import distribute

METHODS = {
    "last": "Как сейчас",
    "season": "Сезонный наивный",
    "avg7": "Среднее за 7 дней",
    "avg28": "Среднее за 28 дней",
    "weekday4": "День недели × 4",
    "balance14": "PROPER · 14 дней",
    "balance56": "PROPER · 56 дней",
    "no_rule": "56 дней без срока",
    "identity": "Баланс потоков",
    "chronos": "Chronos",
    "blend": "PROPER + Chronos",
    "correct": "Коррекция остатков",
    "hybrid": "Гибридный баланс",
}
ML = ["chronos", "blend", "correct", "hybrid"]
TARGETS = dict(
    zip(
        FLOW + ["total", "fresh"] + TAGS,
        [
            "Поступления",
            "Обычные отмены",
            "Завершения",
            "Регламентные отмены",
            "Все открытые",
            "Открытые до 14 суток",
        ]
        + ["Возраст " + t for t in LABELS],
    )
)


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    at: date | None = None
    group: str = "*"
    h: Literal[1, 3, 7, 14, 30] = 7
    method: str = "weekday4"
    target: str = "incoming"
    cap: int = Field(45, ge=0, le=100000)
    period: int = Field(56, ge=1, le=5000)
    flex: bool = False
    refresh: bool = False


def due_counts(ds, g, h):
    x = ds.subset(g)
    # A due date is known at entry. A recorded exit stops exposure only after it happens.
    end = np.minimum(((x.exit.fillna(ds.b) - ds.a) // D).to_numpy(), (ds.b - ds.a).days)
    start = np.maximum(
        ((x.created - ds.a) // D + 1).to_numpy(),
        ((x.due - ds.a) // D + 1 - h).to_numpy(),
    )
    end = np.minimum(end, ((x.due - ds.a) // D).to_numpy())
    use = end >= start
    n = (ds.b - ds.a).days + 2
    return (
        np.bincount(start[use], minlength=n) - np.bincount(end[use] + 1, minlength=n)
    ).cumsum()[:-1]


def stock(ds, g, h, name):
    a, m = panels(ds, g)
    due = due_counts(ds, g, h)
    ranges = list(zip(EDGES, EDGES[1:]))
    if name == "fresh":
        ranges = ranges[:4]
    if name in TAGS:
        ranges = [ranges[TAGS.index(name)]]
    result = {}
    for n in [14, 56]:
        out = pd.Series(0.0, index=a.index)
        for l, r in ranges:
            survivors = pd.Series(m[:, max(l, h) : r].sum(axis=1), index=a.index)
            curr = pd.Series(
                m[:, max(0, l - h) : max(0, r - h)].sum(axis=1), index=a.index
            )
            if r > 350:
                curr = (curr - due).clip(lower=0)
            base = curr.shift(h, fill_value=0).rolling(n).sum()
            rate = (
                survivors.rolling(n)
                .sum()
                .div(base.replace(0, np.nan))
                .fillna(1)
                .clip(0, 1)
            )
            new = pd.Series(m[:, l : min(h, r)].sum(axis=1), index=a.index)
            out += curr * rate + new.rolling(n).mean()
        result["balance" + str(n)] = out
    if name == "total":
        result["no_rule"] = out + due
        result["identity"] = (
            a.total + h * (a.incoming - a.ordinary - a.done).rolling(28).mean() - due
        ).clip(lower=0)
    return result


def flow_daily(s, h, method):
    if method == "last":
        return [s.shift(h - j) for j in range(1, h + 1)]
    if method in ["avg7", "avg28"]:
        return [s.rolling(int(method[3:])).mean()] * h
    if method == "season":
        return [s.shift((7 - j) % 7) for j in range(1, h + 1)]
    return [
        sum(s.shift((7 - j) % 7 + 7 * i) for i in range(4)) / 4 for j in range(1, h + 1)
    ]


def classic(ds, g, h, name):
    a, _ = panels(ds, g)
    s = a[name].astype(float).copy()
    s.iloc[0] = np.nan
    if name in FLOW:
        y = s.rolling(h).sum()
        out = {k: sum(flow_daily(s, h, k)) for k in list(METHODS)[:5]}
        if name == "night":
            out["due"] = pd.Series(due_counts(ds, g, h), index=s.index)
    else:
        y = s
        out = {
            "last": s,
            "season": s.shift((-h) % 7),
            "avg7": s.rolling(7).mean(),
            "avg28": s.rolling(28).mean(),
            "weekday4": sum(s.shift((-h) % 7 + 7 * i) for i in range(4)) / 4,
        }
        out.update(stock(ds, g, h, name))
    return y.shift(-h), out


METHODS["holt"] = "Хольт и Уинтерс"
METHODS["due"] = "Срок 02:00"


def metrics(y, p, l, u):
    ok = y.notna() & p.notna()
    err = (p - y)[ok]
    b = ok & l.notna()
    d = y[ok].sum()
    return [
        int(ok.sum()),
        num(err.abs().mean()),
        num(np.sqrt((err**2).mean())),
        num(err.abs().sum() / d) if d else None,
        num(err.mean()),
        num(((y >= l) & (y <= u))[b].mean()),
        int(b.sum()),
    ]


def num(q):
    return round(float(q), 5) if np.isfinite(q) else None


def membership(ds, g, t, h):
    x = ds.subset(g)
    u = t + h * D
    now = open_at(x, t)
    proj = now[(now.created < u - 350 * D) & (now.due >= u)]
    future = open_at(x, u) if u <= ds.b else None
    fact = set(future[future.created < u - 350 * D].id) if future is not None else None
    expected = set(proj.id)
    return dict(
        expected=len(proj),
        removed=None if fact is None else len(expected - fact),
        missed=None if fact is None else len(fact - expected),
        items=[
            [
                q.id,
                str(q.group),
                day(q.created),
                q.due.isoformat(sep=" ", timespec="minutes"),
                None if fact is None else ("Да" if q.id in fact else "Нет"),
            ]
            for q in proj.itertuples()
        ],
    )


def run(ds, p):
    t = point(ds, p.at)
    g = p.group
    h = p.h
    name = p.target
    k = p.method
    if name not in TARGETS or k not in METHODS:
        raise ValueError("Проверьте показатель и метод.")
    if (
        name == "done"
        and "done" not in ds.info["fields"]
        or name in ("ordinary", "night")
        and "cancel" not in ds.info["fields"]
    ):
        raise ValueError("Для показателя нужна соответствующая дата исхода.")
    a, _ = panels(ds, g)
    y, o = classic(ds, g, h, name)
    from .rolling import (
        holt,
        OUT,
        VAL,
        CUT,
        START,
        infer,
        TARGETS as main,
        base_name,
        daily,
        flowpaths,
    )
    from .live import choices

    mat = holt(a[name], h)
    o["holt"] = pd.Series(mat.sum(1) if name in FLOW else mat[:, -1], index=a.index)
    method = k if name == "incoming" else "weekday4"
    pred = None
    window = slice(max(ds.a + D, t - (p.period - 1) * D), t)
    bounds = {}
    via = "Расчёт по текущей таблице"
    if ds.info["reference"] and g == "*" and name in main and t >= VAL:
        source = pd.read_parquet(
            OUT / "forecast.parquet", filters=[("target", "=", name), ("h", "=", h)]
        )
        source = source.loc[source.origin <= t].set_index("origin")
        for code, v in source.groupby("model"):
            if t not in v.index:
                continue
            bounds[code] = v.low.reindex(y.index), v.high.reindex(y.index)
            if code in ML:
                o[code] = v.pred.reindex(y.index)
        window = slice(max(VAL, window.start), t)
        via = "Архив прогноза по датам"
        if method in ML and t >= START and h == 7:
            import csv

            with (OUT / "plans.csv").open() as table:
                pred = next(
                    (
                        [float(z) for z in row[2:]]
                        for row in csv.reader(table)
                        if row[:2] == [day(t), method]
                    ),
                    None,
                )
    if k in ML and (k not in o or (p.refresh and chronos.is_available()) or (method in ML and pred is None and chronos.is_available())):
        if name not in main or k == "hybrid" and name == "incoming":
            raise ValueError("Для этой серии метод неприменим.")
        if k == "blend" and t < CUT:
            raise ValueError("Недостаточно архивных весов v2. Для подневных срезов используйте offline.projections.")
        start = max(
            window.start - ((56 + h) * D),
            ds.a
            + ({"chronos": 128, "blend": 128, "hybrid": 128, "correct": 185 + h}[k])
            * D,
        )
        if start > t:
            raise ValueError(
                "Для этого метода мало истории. Выберите более позднюю дату."
            )
        origins = pd.date_range(start, t)
        ix = a.index.get_indexer(origins)
        b = base_name(name)
        alpha = choices()[name + "_" + str(h)]["alpha"]
        quant = None
        if name == "incoming":
            if k == "correct":
                vv = flowpaths(ds, g, origins, h)["correct"]
            else:
                quant = infer(a.incoming, ix, h).clip(min=0)
                vv = quant[:, :, 1]
                if k == "blend":
                    base = np.stack(
                        [
                            z.to_numpy()[ix]
                            for z in flow_daily(a.incoming, h, "weekday4")
                        ],
                        1,
                    )
                    vv = alpha * base + (1 - alpha) * vv
            pred = vv[-1].tolist()
            value = vv.sum(1)
        elif k == "hybrid":
            _, bal = daily(ds, g, origins)
            value = bal[name][:, :h].sum(1) if name in FLOW else bal[name][:, h - 1]
        elif k == "correct":
            err = (y - o[b]).shift(h)
            value = (o[b].loc[origins].values + infer(err, ix, h)[:, -1, 1]).clip(min=0)
        else:
            quant = infer(a[name], ix, h).clip(min=0)
            value = quant[:, :, 1].sum(1) if name in FLOW else quant[:, -1, 1]
            if k == "blend":
                value = alpha * o[b].loc[origins].values + (1 - alpha) * value
        o[k] = pd.Series(value, index=origins).reindex(y.index)
        if k == "blend":
            o[k].loc[o[k].index < CUT] = np.nan
        bounds.pop(k, None)
        if k == "chronos" and (name not in FLOW or h == 1):
            bounds[k] = [
                pd.Series(quant[:, -1, j], index=origins).reindex(y.index)
                for j in (0, 2)
            ]
        via = "Локальный запуск Chronos · " + chronos.get_model_info()["device"]
    if k not in o:
        raise ValueError("Этот метод неприменим к показателю.")
    r = []
    days = []
    if k in ML:
        window = slice(max(window.start, o[k].first_valid_index()), t)
    for key, z in o.items():
        if key in bounds:
            l, u = bounds[key]
        else:
            q = (y - z).shift(h).rolling(56, min_periods=28)
            l = (z + q.quantile(0.1)).clip(lower=0)
            u = (z + q.quantile(0.9)).clip(lower=0)
        r.append(
            [
                key,
                METHODS[key],
                num(z.loc[t]),
                *metrics(y.loc[window], z.loc[window], l.loc[window], u.loc[window]),
            ]
        )
        if key == k:
            days = [
                [day(i), num(z.loc[i]), num(y.loc[i]), num(l.loc[i]), num(u.loc[i])]
                for i in z.loc[window].index
            ]
    if days[-1][1] is None:
        raise ValueError(
            "Недостаточно истории. Перенесите дату или выберите «Как сейчас»."
        )
    if method == "holt":
        pred = mat[a.index.get_loc(t)]
    elif method not in ML:
        pred = [s.loc[t] for s in flow_daily(a.incoming.iloc[1:], h, method)]
    if pred is None or not np.isfinite(pred).all():
        pred = [a.incoming.iloc[1:].loc[:t].mean()] * h
        method = "среднее доступных дней"
    plan = [
        [
            day(t + i * D),
            num(v),
            int(b),
            num(e),
            int(a.incoming[t + (i + 1) * D]) if t + (i + 1) * D <= ds.b else None,
        ]
        for i, (v, b, e) in enumerate(distribute(pred, p.cap, p.flex))
    ]
    return dict(
        via=via,
        members=membership(ds, g, t, h) if name == "d350" else None,
        days=days,
        metrics=r,
        plan=plan,
        plan_method=METHODS.get(method, method),
        expected=num(sum(pred)),
        deficit=num(sum(i[3] for i in plan)),
        as_of=day(t),
        until=day(t + h * D),
        target=name,
        method=METHODS[k],
        version=chronos.get_model_info()["version"] if k in ML else "PROPER 1.0",
        h=h,
    )
