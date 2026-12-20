"""Daily single-attempt queue. Separate arrival information, planning and evaluation."""

import heapq
import json
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from . import storage as st
from .analytics import D, np, pd
from .planning import staffing
from .scoring import scores


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    start: date
    end: date
    group: str = "*"
    cap: int = Field(24, ge=0, le=100000)
    mode: Literal["direct", "staff", "weekly"] = "direct"
    weekly: int = Field(168, ge=0, le=700000)
    managers: int = Field(5, ge=0, le=1000)
    hours: float = Field(8, gt=0, le=24)
    utilization: float = Field(0.75, ge=0, le=1)
    minutes: float = Field(40, ge=0.1, le=1440)
    wait: int = Field(3, ge=1, le=30)
    resource: int = Field(100, ge=0, le=100)
    goal: float = Field(0.8, ge=0, le=1)
    track: Literal["A", "B"] = "A"
    source: Literal["model", "reference", "fifo"] = "reference"
    method: str = "auto"
    low: int = Field(0, ge=0, le=5000)
    high: int = Field(36, ge=1, le=5000)
    hour: int = Field(9, ge=0, le=23)
    carry: bool = True
    batch: bool = False
    exclude: bool = False
    refresh: bool = False


def config():
    return json.loads((st.ROOT / "config/strategies.json").read_text("utf-8"))


def daily_cap(p):
    return (
        p.weekly
        if p.mode == "weekly"
        else p.cap
        if p.mode == "direct"
        else staffing(p.managers, p.hours, p.utilization, p.minutes)
    )


from .reference import START, END, target, transition
from .live import weekplans
from .features import baselines
from .planning import bounded
import statistics as stat


def prepare(ds, p):
    begin = pd.Timestamp(p.start)
    end = pd.Timestamp(p.end) + D
    n = (end - begin).days
    if not ds.a <= begin < end <= ds.b or n > 366:
        raise ValueError("Нужны 1–366 дней наблюдений.")
    if p.source != "fifo" and not {"done", "cancel"} <= set(ds.info["fields"]):
        raise ValueError("Для сравнения нужны даты обоих исходов.")
    if p.source != "fifo" and (begin < START or end + 14 * D > ds.b):
        raise ValueError(
            "Для сравнения H14 нужны заявки с 3 августа 2026 и полный горизонт исхода. На исходной базе последняя дата — 22 октября."
        )
    if p.source == "reference" and (end > END or not ds.info["reference"]):
        raise ValueError("Эталон относится только к исходной базе с 03.08 по 22.10.")
    x = ds.subset(p.group)
    x = x[(x.created >= begin) & (x.created < end)]
    if p.exclude:
        if not ds.info["reference"]:
            raise ValueError("Контроль повторов требует исходную историю.")
        x = x.loc[transition(ds.x).loc[x.index].eq(0)]
    x = x.sort_values(["created", "id"])
    if not len(x):
        raise ValueError("Нет поступлений за период.")
    if p.hour + p.hours > 24:
        raise ValueError("Смена должна завершиться до конца дня.")
    if (
        p.mode == "staff"
        and p.managers * p.hours * 60 * p.utilization / p.minutes > 5000
    ):
        raise ValueError("Лимит сценария — 5000 мест за день.")
    plans, via, methods = (
        ({"fixed": np.ones(n)}, "Пакетное сравнение", {})
        if p.batch
        else weekplans(ds, p.group, begin, n, p.source != "fifo", p.refresh, p.method)
    )
    ranks = {
        "fifo": [0] * len(x),
        "random": np.random.default_rng(19).random(len(x)).tolist(),
    }
    if p.source != "fifo":
        f = baselines(ds).loc[x.id]
        ranks.update(points=f.points.tolist(), lr=f.lr.tolist())
        for track in ("A", "B"):
            lookup = scores(ds, x, track, p.source)
            if any(i not in lookup for i in x.id):
                raise ValueError("Не все заявки имеют оценку H14.")
            ranks[track] = [lookup[i] for i in x.id]
    a = (x.created - begin).dt.total_seconds().tolist()
    z = (x.exit.fillna(end + 31 * D) - begin).dt.total_seconds().tolist()
    y = target(x).tolist()
    return dict(
        n=n,
        begin=begin,
        plans=plans,
        via=via,
        methods=methods,
        ranks=ranks,
        a=a,
        z=z,
        y=y,
        ids=x.id.tolist(),
        days=[int(t // 86400) for t in a],
        complete=end + 14 * D <= ds.b and "done" in ds.info["fields"],
    )


def budget(p, n):
    rate = daily_cap(p)
    return round((rate if p.mode == "weekly" else rate * 7) * n / 7 * p.resource / 100)


def schedule(p, w, b):
    return sum(
        [
            bounded(budget_i, w[i : i + 7], p.low, p.high)
            for i, budget_i in [
                (j, round(b * min(len(w), j + 7) / len(w)) - round(b * j / len(w)))
                for j in range(0, len(w), 7)
            ]
        ],
        [],
    )


def play(data, p, plan, rank, detail=False):
    n = data["n"]
    arr = data["a"]
    ends = data["z"]
    days = data["days"]
    labels = data["y"]
    ids = data["ids"]
    m = len(arr)
    q = []
    i = 0
    selected = {}
    deadline = p.wait * 86400
    for j, cap in enumerate(plan):
        if p.batch:
            while i < m and days[i] == j:
                heapq.heappush(q, (-rank[i], arr[i], ids[i], i))
                i += 1
            for _ in range(min(cap, len(q))):
                selected[heapq.heappop(q)[-1]] = None
            q.clear()
        else:
            for slot in range(cap):
                t = j * 86400 + 3600 * (p.hour + (slot + 0.5) * p.hours / cap)
                while i < m and arr[i] <= t:
                    heapq.heappush(q, (-rank[i], arr[i], ids[i], i))
                    i += 1
                while q:
                    k = heapq.heappop(q)[-1]
                    if (
                        ends[k] <= t
                        or arr[k] + deadline <= t
                        or (not p.carry and days[k] < j)
                    ):
                        continue
                    selected[k] = t
                    break
                if i == m and not q:
                    break
    # Evaluate only after replay. The batch design does not imply timely service.
    ok = sum(labels[k] for k in selected)
    num = len(selected)
    positive = sum(labels)
    total = sum(plan)
    d = dict(
        hits=ok if data["complete"] else None,
        selected=num,
        success=positive if data["complete"] else None,
        slots=total,
        precision=ok / num if num and data["complete"] else None,
        recall=ok / positive if positive and data["complete"] else None,
        util=num / total if total else None,
        idle=total - num,
    )
    if not detail:
        return d
    closed = late = left = 0
    wait = []
    daily = [[0, 0, 0, 0, 0] for j in plan]
    coh = [0] * ((n + 6) // 7)
    for k, j in enumerate(days):
        daily[j][0] += 1
        if k in selected:
            t = selected[k]
            daynum = j if p.batch else int(t // 86400)
            if not p.batch:
                assert arr[k] <= t < min(arr[k] + deadline, ends[k])
                wait.append((t - arr[k]) / 3600)
            daily[daynum][1] += 1
            daily[daynum][2] += labels[k]
            coh[j // 7] += labels[k]
        elif p.batch:
            left += 1
        else:
            exp = (
                arr[k] + deadline
                if p.carry
                else min(arr[k] + deadline, (j + 1) * 86400)
            )
            if ends[k] <= exp and ends[k] < 86400 * n:
                closed += 1
                daily[int(ends[k] // 86400)][3] += 1
            elif exp <= 86400 * n:
                late += 1
                daily[min(n - 1, int((exp - 0.00001) // 86400))][4] += 1
            else:
                left += 1
    assert (
        closed + late + left + num == m
        and sum(coh) == ok
        and all(v[1] <= c for v, c in zip(daily, plan))
    )
    return dict(
        **d,
        timely=None if p.batch else num,
        closed=None if p.batch else closed,
        expired=None if p.batch else late,
        pending=left,
        mean=stat.mean(wait) if wait else None,
        median=stat.median(wait) if wait else None,
        cohort=coh if data["complete"] else [],
        daily=[
            ([a, b, c if data["complete"] else None, u, v, cap])
            for (a, b, c, u, v), cap in zip(daily, plan)
        ],
        selected_ids=[ids[k] for k in selected],
    )


def compare(data, p, b, detail=True):
    plans = {
        k: schedule(p, v, b)
        for k, v in data["plans"].items()
        if not p.batch or k == "fixed"
    }
    out = {
        code: play(data, p, plans[m], data["ranks"][r], detail)
        for code, (_, m, r) in config().items()
        if m in plans and r in data["ranks"]
    }
    assert all(z["slots"] == b for z in out.values())
    return out


def simulate(ds, p):
    data = prepare(ds, p)
    n = data["n"]
    b = budget(p, n)
    results = compare(data, p, b)
    for v in results.values():
        v.pop("selected_ids")
    rate = b / n

    def frontier():
        grid = []
        best = {k: None for k in results}
        # Search an integer daily budget, never assume monotone results for adaptive schedules.
        for c in range(p.low, min(p.high, 120) + 1) if data["complete"] else ():
            trial = compare(data, p, c * n, False)
            grid.append([c, *[v["recall"] for v in trial.values()]])
            for k, v in trial.items():
                if (
                    best[k] is None
                    and v["recall"] is not None
                    and v["recall"] >= p.goal
                ):
                    best[k] = [c, c * n, v["selected"]]
        return grid, best

    # Only the curves are reused when the requested total or economics changes.
    key = [
        "frontier-v2",
        ds.info["key"],
        p.model_dump(
            exclude={
                "resource",
                "refresh",
                "weekly",
                "cap",
                "mode",
                "minutes",
                "managers",
                "utilization",
            }
        ),
        config(),
        {k: st.digest(v.tobytes()) for k, v in data["plans"].items()},
        st.digest(json.dumps(data["ranks"]).encode()),
    ]
    grid, best = st.cached(key, frontier, refresh=p.refresh)
    return dict(
        strategies=results,
        capacity=rate,
        volume=len(data["a"]),
        days=n,
        method=data["methods"],
        via=data["via"],
        grid=grid,
        best=best,
        profiles={k: v.tolist() for k, v in data["plans"].items()},
        labels={k: v[0] for k, v in config().items() if k in results},
        batch=p.batch,
    )
