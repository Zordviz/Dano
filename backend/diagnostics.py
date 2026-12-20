"""Independent event replay. Iterate over the currently available unselected panel at each slot."""

import numpy as np
import pandas as pd
from .reference import OUT, START, END, linked
from .data import D


def run(ds):
    x = (
        ds.x[ds.x.created.between(START, END, inclusive="left")]
        .sort_values(["created", "id"])
        .copy()
    )
    scores = linked(ds).loc[x.id].A.to_numpy()
    ar = (x.created - START).dt.total_seconds().to_numpy()
    ex = (x.exit.fillna(ds.b) - START).dt.total_seconds().to_numpy()
    y = (x.done.notna() & (x.done <= x.created + 14 * D)).to_numpy()
    ids = x.id.to_numpy()
    stored = pd.read_csv(OUT / "assignment.csv", dtype={"id": str})
    cal = pd.read_csv(OUT / "schedule.csv")
    res = []
    for k in ["S1", "S4", "S5", "S6", "HF", "CA"]:
        plan = cal.loc[
            (cal["case"] == "main") & (cal.strategy == k), "budget"
        ].to_list()
        assert (
            len(plan) == 81
            and sum(plan) == 1944
            and all(
                sum(plan[j : j + 7]) == 24 * len(plan[j : j + 7])
                for j in range(0, 81, 7)
            )
        )
        for wait in [24, 48, 72, 168]:
            used = np.zeros(len(x), bool)
            order = []
            ts = []
            for day, n in enumerate(plan):
                for i in range(n):
                    sec = 86400 * day + 32400 + (2 * i + 1) * 14400 / n
                    active = np.flatnonzero(
                        (ar <= sec) & (ex > sec) & (ar > sec - wait * 3600) & ~used
                    )
                    if active.size:
                        idx = (
                            active[0]
                            if k in ["S1", "HF"]
                            else active[np.argmax(scores[active])]
                        )
                        used[idx] = True
                        order.append(idx)
                        ts.append(sec)
            if wait == 72:
                assert stored[stored.strategy == k].id.to_list() == ids[order].tolist()
            durations = (np.array(ts) - ar[order]) / 3600
            res.append(
                dict(
                    strategy=k,
                    hours=wait,
                    hits=int(y[used].sum()),
                    selected=len(ts),
                    mean_hours=durations.mean(),
                    within_one_day=int((durations < 24).sum()),
                    h14_within_one_day=int(y[order][durations < 24].sum()),
                )
            )
    pd.DataFrame(res).to_csv(OUT / "replay.csv", index=False)
    screens = []
    for hour in [1, 3, 6, 12, 24, 48, 72]:
        for outcome in [0, 1]:
            eligible = y == outcome
            screens.append(
                [
                    hour,
                    outcome,
                    int(eligible.sum()),
                    int(((ex - ar > hour * 3600) & eligible).sum()),
                ]
            )
    pd.DataFrame(
        screens, columns=["hours", "success14", "applications", "open"]
    ).to_csv(OUT / "availability.csv", index=False)
    print(
        "Independent replay: 6 exact ordered lists of 1944. All weekly budgets verified."
    )


if __name__ == "__main__":
    from .data import get

    run(get())
