"""Relative to S1 at an identical capacity. Fixed labor costs cancel."""

from .simulation import Field, Scenario


class Economics(Scenario):
    wage: float = Field(0, ge=0, le=1e8)
    margin: float = Field(0, ge=0, le=1e10)
    cost: float = Field(0, ge=0, le=1e11)
    opex: float = Field(0, ge=0, le=1e11)
    effect: float = Field(0, ge=0, le=1)
    strategy: str = "S6"


def scenario(p, r):
    v = r["strategies"].get(p.strategy)
    if not v or v["hits"] is None:
        raise ValueError("Выберите доступную стратегию с наблюдаемым H14.")
    base = r["strategies"]["S1"]
    dh = v["hits"] - base["hits"]
    delta_cost = 0 if p.strategy == "S1" else p.cost + p.opex
    margins = sorted(set([0, 10000, 30000, 60000, 100000, p.margin]))
    effects = sorted(set([0, 0.005, 0.01, 0.05, 0.1, 0.25, p.effect]))
    net = lambda m, e: round(dh * e * m - delta_cost, 2) or 0
    hours = (
        p.managers * p.hours * r["days"]
        if p.mode == "staff"
        else v["slots"] * p.minutes / 60
    )

    def boundary(m):
        return delta_cost / (m * dh) if dh * m > 0 else None

    return dict(
        hours=hours,
        labor=hours * p.wage,
        total=delta_cost,
        delta=dh,
        net=net(p.margin, p.effect),
        threshold=boundary(p.margin),
        margins=margins,
        effects=effects,
        breaks=[boundary(m) for m in margins],
        matrix=[[net(m, e) for m in margins] for e in effects],
    )
