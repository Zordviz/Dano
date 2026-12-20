"""Strict adapters. Only trusted, locally installed Python code may build features."""

import json
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import data
from . import storage as st
from .analytics import D, open_at, pd, point


from .h14 import adapters
from .reference import linked


def payload(ds, tr):
    state = st.state("scores" + tr)
    return state if state and state["dataset"] == ds.info["key"] else None


def upload(ds, raw, name, tr):
    if Path(name).suffix.lower() not in (".csv", ".json", ".parquet"):
        raise ValueError("Для оценок нужны CSV, JSON или Parquet.")
    if "id" not in ds.info["fields"]:
        raise ValueError("Нужны исходные ID, а не номера строк.")
    x = data.read(raw, name).rename(columns={"order_num": "id"})
    if (
        not len(x)
        or not x.columns.is_unique
        or not {"horizon_days", "id", "probability", "as_of", "trained_until", "track"}
        <= set(x)
    ):
        raise ValueError(
            "Нужны horizon_days=14, id, probability, as_of, trained_until, track."
        )
    if not pd.to_numeric(x.horizon_days, errors="coerce").eq(14).all():
        raise ValueError("Только H14.")
    x["id"] = x.id.astype("string").str.strip()
    known = ds.x.set_index("id").created
    if (
        x.id.duplicated().any()
        or not x.id.isin(known.index).all()
        or not x.track.eq(tr).all()
    ):
        raise ValueError("ID повторяется, не найден или указан другой Track.")
    p = pd.to_numeric(x.probability, errors="coerce")
    if not p.between(0, 1).all():
        raise ValueError("Вероятность должна быть от нуля до единицы.")
    t = data.timestamps(x.as_of, "as_of")
    train = data.timestamps(x.trained_until, "trained_until")
    if (
        not t.eq(x.id.map(known)).all()
        or not (train.dt.normalize() < t.dt.normalize()).all()
    ):
        raise ValueError(
            "as_of должен совпадать с подачей, обучение заканчивается до дня подачи."
        )
    state = dict(
        dataset=ds.info["key"],
        track=tr,
        count=len(x),
        data=dict(zip(x.id, p.astype(float))),
        hash=st.digest(raw),
    )
    st.record("scores" + tr, state)
    return {"rows": len(x)}


def scores(ds, x, tr, source):
    if source == "reference":
        return linked(ds)[tr].to_dict()
    if source == "payload":
        meta = payload(ds, tr)
        if not meta:
            raise HTTPException(409, "Готовые оценки не загружены.")
        return meta["data"]
    if source != "model":
        return {}
    adapter = adapters[tr]
    mi = adapter.get_model_info(ds)
    if not mi["available"]:
        raise HTTPException(409, mi["error"])
    return st.cached(
        [
            "score",
            ds.info["key"],
            tr,
            mi["version"],
            st.digest(adapter.path.read_bytes()),
            st.digest((adapter.root / "calibration.json").read_bytes()),
            st.digest(json.dumps(x.id.tolist()).encode()),
        ],
        lambda: adapter.score_applications(ds, x),
    )


class Score(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    group: str = "*"
    track: Literal["A", "B"] = "A"
    source: Literal["fifo", "model", "payload", "reference"] = "fifo"
    at: date | None = None
    search: str = Field("", max_length=100)
    min: float = Field(0, ge=0, le=1)
    maxage: int = Field(0, ge=0, le=5000)
    limit: int = Field(20, ge=0, le=100000)
    sort: Literal["rank", "new", "old", "id"] = "rank"
    explain: str | None = None
    offset: int = Field(0, ge=0, le=500000)


def queue(ds, p):
    t = point(ds, p.at)
    x = open_at(ds.subset(p.group), t).copy()
    if p.source != "fifo":
        x = x[(x.created > t - 14 * D) & (x.created >= pd.Timestamp("2026-08-03"))]
    if p.maxage:
        x = x[(t - x.created) < p.maxage * D]
    if p.search:
        x = x[
            x[["id", "make", "model"]]
            .apply(
                lambda c: c.str.contains(p.search, regex=False, na=False, case=False)
            )
            .any(axis=1)
        ]
    if p.explain is not None:
        x = x[x.id == p.explain]
        if p.source != "model" or len(x) != 1:
            raise ValueError(
                "Объяснения доступны только для подключённой модели и одной записи."
            )
        return adapters[p.track].explain_prediction(ds, x)
    ps = scores(ds, x, p.track, p.source)
    x["p"] = x.id.map(ps)
    missing = int(x.p.isna().sum())
    if p.source != "fifo":
        x = x[x.p.ge(p.min)].sort_values(
            ["p", "created", "id"], ascending=[False, True, True]
        )
    x["rank"] = range(1, len(x) + 1)
    if p.sort != "rank":
        x = x.sort_values(
            "id" if p.sort == "id" else "created",
            ascending=p.sort != "new",
            kind="stable",
        )

    def row(r):
        return [
            r.id,
            r.created.isoformat(sep=" ", timespec="seconds"),
            str(r.group),
            round((t - r.created) / D, 2),
            None if pd.isna(r.make) else str(r.make),
            None if pd.isna(r.model) else str(r.model),
            None if pd.isna(r.p) else float(r.p),
            int(r.rank),
            "На срезе" if r.rank <= p.limit else "Резерв",
        ]

    return dict(
        rows=[row(r) for r in x.iloc[p.offset : p.offset + 25].itertuples()],
        selected=[row(r) for r in x.nsmallest(p.limit, "rank").itertuples()],
        total=len(x),
        missing=missing,
    )
