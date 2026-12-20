"""Pre-specified chronological replay. No model selection on test labels."""

from .simulation import Scenario, START, END, prepare, D, compare, budget, play, pd, np
from .data import get
from .reference import OUT


def experiment(ds):
    p = Scenario(start=START.date(), end=(END - D).date())
    rows = []
    pair = []
    weekly = []
    rates = []
    paths = []
    daily = []
    raw = prepare(ds, p)
    train = ds.x.created.between(START - 28 * D, START, inclusive="left").sum() / 28

    def run(name, q, data=None):
        if data is None:
            data = prepare(ds, q)
        r = compare(data, q, budget(q, data["n"]))
        for k, v in r.items():
            rows.append(
                dict(
                    case=name,
                    strategy=k,
                    volume=len(data["a"]),
                    **{f: z for f, z in v.items() if not isinstance(z, list)},
                )
            )
            if name in ("main", "model", "full_weeks", "exclude"):
                for i, h in enumerate(v["cohort"]):
                    weekly.append([name, k, i + 1, min(7, data["n"] - 7 * i), h])
                for i, a in enumerate(v["daily"]):
                    daily.append([name, k, str((data["begin"] + i * D).date()), *a])
            if name == "main":
                for i, app in enumerate(v["selected_ids"]):
                    paths.append([k, i, app])
        for a, b in [
            ("S6", "S1"),
            ("S6", "S4"),
            ("S6", "S5"),
            ("S4", "S1"),
            ("HF", "S1"),
            ("S5", "S4"),
            ("S6", "S3"),
        ]:
            if a not in r or b not in r:
                continue
            delta = np.subtract(r[a]["cohort"], r[b]["cohort"])
            n = data["n"] // 7
            rec = dict(
                case=name,
                diff=a + "-" + b,
                delta=int(delta.sum()),
                weeks=n,
                full_delta=int(delta[:n].sum()),
                wins=int((delta[:n] > 0).sum()),
                ties=int((delta[:n] == 0).sum()),
            )
            if n >= 10:
                for L in [1, 2, 3]:
                    ix = np.random.default_rng(19).integers(
                        0, n, (10000, (n + L - 1) // L)
                    )
                    draw = (ix[:, :, None] + np.arange(L)).reshape(10000, -1)[:, :n] % n
                    vals = delta[draw].sum(1)
                    rec["low" + str(L)], rec["high" + str(L)] = np.quantile(
                        vals, [0.025, 0.975]
                    )
            pair.append(rec)
        return r

    res = run("main", p, raw)
    run("model", p.model_copy(update=dict(source="model")))
    run("exclude", p.model_copy(update=dict(exclude=True)))
    run("full_weeks", p.model_copy(update=dict(end=(START + 76 * D).date())))
    run("first6", p.model_copy(update=dict(end=(START + 41 * D).date())))
    run(
        "last5",
        p.model_copy(
            update=dict(start=(START + 42 * D).date(), end=(START + 76 * D).date())
        ),
    )
    for opts in [
        dict(wait=1),
        dict(wait=7),
        dict(carry=False),
        dict(high=24),
        dict(high=30),
        dict(high=48),
        dict(low=20, high=28),
        dict(hour=8),
        dict(hour=10),
    ]:
        run(str(opts), p.model_copy(update=opts), raw)
    for c in range(20, 101, 10):
        cap = round(c * train / 100)
        for k, v in run(
            "pct" + str(c),
            p.model_copy(update=dict(high=max(cap, round(cap * 1.5)), cap=cap)),
            raw,
        ).items():
            rates.append(
                [
                    c,
                    train,
                    cap,
                    k,
                    v["slots"],
                    v["hits"],
                    v["recall"],
                    v["precision"],
                    v["selected"],
                ]
            )
    for cap in [18, 24, 32]:
        rr = run(
            "batch" + str(cap), p.model_copy(update=dict(batch=True, cap=cap)), raw
        )
        rankB = play(
            raw,
            p.model_copy(update={"batch": True}),
            [cap] * 81,
            raw["ranks"]["B"],
            True,
        )
        assert [rr["S1"]["hits"], rr["S4"]["hits"], rankB["hits"]] == {
            18: [114, 186, 248],
            24: [163, 223, 276],
            32: [213, 271, 298],
        }[cap]
    for file, records, cols in [
        ("experiment", rows, None),
        ("paired", pair, None),
        (
            "capacity",
            rates,
            "pct pre_mean cap strategy slots hits recall precision selected",
        ),
        ("weekly", weekly, "case strategy week days hits"),
        ("assignment", paths, "strategy order id"),
        (
            "schedule",
            daily,
            "case strategy day arrivals served hits closed expired budget",
        ),
    ]:
        pd.DataFrame(records, columns=cols.split() if cols else None).to_csv(
            OUT / (file + ".csv"), index=False
        )
    print({k: v["hits"] for k, v in res.items()})


if __name__ == "__main__":
    experiment(get())
