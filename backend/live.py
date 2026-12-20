"""Shared planning forecasts. Fixed parameters learned only before the evaluation period."""

import numpy as np, pandas as pd, json
from .rolling import OUT, START, D, chronos, day, flowpaths


def choices():
    return json.loads((OUT / "choices.json").read_text(encoding="utf8"))


def weekplans(ds, g, begin, n, neural=True, refresh=False, override="auto"):
    config = choices()["planning"]
    classic_name = config["classic"] if begin >= START else "weekday4"
    hybrid_name = config["hybrid"] if begin >= START else "correct"
    use = (
        neural
        and begin >= START
        and (begin - ds.a).days >= 156
        and chronos.is_available()
    )
    origins = pd.date_range(begin, periods=(n + 6) // 7, freq="7D")
    if ds.info["reference"] and g == "*" and begin >= START and not (refresh and chronos.is_available()):
        plans = pd.read_csv(OUT / "plans.csv").set_index(["origin", "method"])
        matrix = {
            m: np.vstack([plans.loc[(day(t), m)].values for t in origins])
            for m in plans.index.get_level_values(1).unique()
            if (neural and begin >= START) or m not in ("correct", "chronos", "blend")
        }
        via = "Готовые прогнозы по датам"
    elif begin >= ds.a + 28 * D:
        matrix = flowpaths(ds, g, origins, 7, use)
        if use:
            w = choices()["incoming_7"]["alpha"]
            matrix["blend"] = w * matrix["weekday4"] + (1 - w) * matrix["chronos"]
        via = "Расчёт по истории до каждой недели"
    else:
        return {"fixed": np.ones(n)}, "Нет 28 дней истории", {}
    lookup = {"classic": classic_name, "hybrid": hybrid_name, "direct": "chronos"}
    if override != "auto":
        if override not in matrix:
            raise ValueError("Метод плана недоступен. Выберите автоматический режим.")
        lookup["chosen"] = override
    out = {"fixed": np.ones(n)}
    for k, m in lookup.items():
        if m in matrix:
            out[k] = matrix[m].reshape(-1)[:n]
    return out, via, lookup
