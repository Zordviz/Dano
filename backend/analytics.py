"""Snapshots immediately before midnight. Half-open calendar intervals."""

from .data import D, day, np, pd

EDGES = [0, 1, 3, 7, 14, 30, 90, 350, 100000]
LABELS = ["< 1", "1–3", "3–7", "7–14", "14–30", "30–90", "90–350", "350+"]
TAGS = ["d" + str(i) for i in EDGES[:-1]]
FLOW = ["incoming", "ordinary", "done", "night"]


def point(ds, t=None):
    d = pd.Timestamp(t) if t else ds.b
    if not ds.a < d <= ds.b:
        raise ValueError("Срез должен быть после начала и не позже конца наблюдения.")
    return d


def open_at(x, t):
    return x[(x.created < t) & (x.exit.isna() | (x.exit >= t))]


def panels(ds, g):
    if g in ds.frames:
        return ds.frames[g]
    x = ds.subset(g)
    n = (ds.b - ds.a).days
    idx = lambda r: ((r - ds.a) // D).to_numpy(int)
    hist = lambda r: np.bincount(idx(r.dropna()) + 1, minlength=n + 1)
    a = pd.DataFrame(
        dict(
            incoming=hist(x.created),
            night=hist(x.cancel[x.night]),
            ordinary=hist(x.cancel[~x.night]),
            done=hist(x.done),
        ),
        index=pd.date_range(ds.a, ds.b),
    )
    a["total"] = (a.incoming - a.ordinary - a.night - a.done).cumsum()
    b = idx(x.created)
    en = idx(x.exit.fillna(ds.b))
    m = np.zeros((n + 1, 367), dtype=np.int64)
    for k in range(min(n, 366)):
        t = b + k + 1
        m[:, k] = np.bincount(t[(en >= t) & (t <= n)], minlength=n + 1)
    m[:, -1] = a.total - m.sum(axis=1)
    for name, l, r in zip(TAGS, EDGES, EDGES[1:]):
        a[name] = m[:, l:r].sum(axis=1)
    a["fresh"] = m[:, :14].sum(axis=1)
    if len(ds.frames) >= 10:
        ds.frames.pop(next(iter(ds.frames)))
    ds.frames[g] = a, m
    return a, m


def changes(x, l, t, k):
    y = x[(x.exit >= l) & (x.exit < t)]
    i = int(((x.created >= l) & (x.created < t)).sum())
    cross = x.created + k * D
    n = int(((cross >= l) & (cross < t) & (x.exit.isna() | (x.exit >= cross))).sum())
    # Event at exactly k days is attributed to the older group.

    def row(j):
        v = y[(y.age < k) == j]

        def count(d):
            return int(((open_at(x, d).created >= d - k * D) == j).sum())

        a = count(l)
        b = count(t)
        return [
            a,
            i if j else 0,
            int((v.cancel.notna() & ~v.night).sum()),
            int(v.night.sum()),
            int(v.done.notna().sum()),
            -n if j else n,
            b,
            b - a,
        ]

    return [row(True), row(False)]


def analyze(ds, g, t, period, k, gap, deep, age_filter="all"):
    t = point(ds, t)
    l = max(ds.a, t - period * D)
    x = ds.subset(g)
    a, m = panels(ds, g)
    j = (t - ds.a).days
    f = a.loc[l:t].copy()
    f.fresh = m[(l - ds.a).days : j + 1, :k].sum(axis=1)
    z = f.iloc[1:]
    w = z.tail(7)
    out = dict(
        start=day(l),
        end=day(t),
        segments=LABELS,
        ages=f.iloc[-1][TAGS].astype(int).tolist(),
        current=int(f.total.iloc[-1]),
        fresh=int(f.fresh.iloc[-1]),
        in7=int(w.incoming.sum()),
        days=len(w),
        move=changes(x, max(l, t - 7 * D), t, k),
        daily=[
            [day(d - D), *map(int, v)]
            for d, v in z[["total", "fresh"] + FLOW].iterrows()
        ],
    )
    if not deep:
        return out
    b = x[(x.created >= l) & (x.created < t)]
    y = x[(x.exit >= l) & (x.exit < t)]
    c = y[y.cancel.notna() & ~y.night].sort_values(["group", "exit"])
    runs = (
        (c.exit.diff().dt.total_seconds() > gap)
        | c.group.ne(c.group.shift())
        | c.exit.dt.normalize().ne(c.exit.dt.normalize().shift())
    ).cumsum()
    series = []
    for _, q in c[runs.duplicated(keep=False)].groupby(runs):
        if len(q) < 4:
            continue
        if age_filter == "young" and not (q.age < k).all():
            continue
        if age_filter == "older" and not (q.age >= k).all():
            continue
        series.append(
            [
                q.exit.iloc[0].strftime("%d.%m.%Y %H:%M:%S"),
                str(q.group.iloc[0]),
                len(q),
                round((q.exit.max() - q.exit.min()).total_seconds(), 3),
                int((q.age < k).sum()),
                int(q.blank.sum())
                if {"make", "model"} <= set(ds.info["fields"])
                else None,
                "Да" if q.created.is_monotonic_increasing else "Нет",
            ]
        )
    groups = []
    cohorts = []
    for name, p in ds.x.groupby("group"):
        r = p[(p.created >= l) & (p.created < t)]
        e = p[(p.exit >= l) & (p.exit < t)]
        o = open_at(p, t)
        mature = r[r.created + 14 * D < t]
        complete = bool(
            "done" in ds.info["fields"]
            and "cancel" in ds.info["fields"]
            and len(mature)
        )
        cohorts.append(
            [
                str(name),
                len(mature),
                round(100 * (mature.done.notna() & (mature.age <= 14)).mean(), 2)
                if complete
                else None,
                round(100 * (mature.cancel.notna() & (mature.age <= 14)).mean(), 2)
                if complete
                else None,
                round(100 * (~(mature.age <= 14)).mean(), 2) if complete else None,
            ]
        )
        groups.append(
            [
                str(name),
                len(r),
                int(r.repeat.sum()) if "client" in ds.info["fields"] else None,
                int(r.blank.sum())
                if {"make", "model"} <= set(ds.info["fields"])
                else None,
                len(o),
                int((o.created >= t - k * D).sum()),
                int(e.cancel.notna().sum()),
                int(e.night.sum()),
                int(e.done.notna().sum()),
            ]
        )
    u = ds.x[ds.x.created < t].dropna(subset=["client"])
    first = u.drop_duplicates("client")
    six = first[(first.group == "6") & (first.created <= t - 90 * D)]
    deals = u[u.done < t].merge(
        six[["client", "created"]], on="client", suffixes=("", "_first")
    )
    deals = (
        deals[deals.done.le(deals.created_first + 90 * D)]
        .sort_values("done")
        .drop_duplicates("client")
    )
    due = x[(x.due >= l) & (x.due < t) & (x.exit.isna() | (x.exit >= x.due))]
    out.update(
        groups=groups,
        flags=flags(ds, g, t, l),
        due=len(due),
        matched=int((due.night & (due.exit < t)).sum()),
        cohorts=cohorts,
        series=sorted(series, key=lambda q: -q[2]),
        repeat=int(b.repeat.sum()) if "client" in ds.info["fields"] else None,
        ordinary=len(c),
        night=int(y.night.sum()),
        done=int(y.done.notna().sum()),
        incoming=len(b),
        paths=[len(six), len(deals), int((deals.group != "6").sum())],
        heat=np.histogram2d(
            c.exit.dt.weekday, c.exit.dt.hour, bins=[np.arange(8), np.arange(0, 25, 2)]
        )[0]
        .astype(int)
        .tolist(),
        cancel_age=np.histogram(c.age, bins=EDGES)[0].tolist(),
        done_age=np.histogram(y.age[y.done.notna()], bins=EDGES)[0].tolist(),
    )
    return out


def flags(ds, g, t, l):
    """Calendar day scanner. History precedes test day, never includes its numerator."""
    rows = []
    n = (t - ds.a).days
    for name, z in ds.subset(g).groupby("group"):
        y = z[z.created < t]
        start = ((y.created - ds.a) // D).to_numpy(int)
        end = ((y.exit.fillna(t).clip(upper=t) - ds.a) // D).to_numpy(int)
        # Age at start of observation day is in [90,350).
        first = start + 90 + (y.created != y.created.dt.normalize()).to_numpy(int)
        stop = np.minimum(
            end + 1, start + 350 + (y.created != y.created.dt.normalize()).to_numpy(int)
        )
        use = (first < stop) & (first < n)
        stock = np.cumsum(
            np.bincount(first[use], minlength=n + 1)
            - np.bincount(np.minimum(n, stop[use]), minlength=n + 1)
        )[:n]
        ev = (first <= end) & (stop > end) & (end < n) & y.cancel.notna().to_numpy()
        count = np.bincount(end[ev], minlength=n)
        prev = (
            pd.Series((count + 1) / (stock + 2))
            .where(stock >= 20)
            .shift()
            .rolling(56, min_periods=14)
            .quantile(0.95)
        )
        for j in np.flatnonzero(
            (stock >= 20)
            & (count >= 8)
            & (count > 0.10 * stock)
            & (count > prev.to_numpy() * stock)
        ):
            if ds.a + j * D >= l:
                rows.append(
                    [
                        day(ds.a + j * D),
                        str(name),
                        int(stock[j]),
                        int(count[j]),
                        round(count[j] / stock[j] * 100, 2),
                        round(100 * max(0.1, prev.iloc[j]), 2),
                    ]
                )
    return sorted(rows)
