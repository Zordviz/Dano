"""Audit of the immutable score export. Neither the label nor a score is a join key."""

import json
import numpy as np, pandas as pd
from . import storage as st
from .data import D

START = pd.Timestamp("2026-08-03")
END = pd.Timestamp("2026-10-23")
OUT = st.ROOT / "results"


def target(x):
    return (x.done.notna() & ((x.done - x.created) <= 14 * D)).astype(int)


def transition(x):
    return (x.make.notna() & x.groupby("client").make.shift().isna() & x.repeat).astype(
        int
    )


def linked(ds):
    if not ds.info["reference"]:
        raise ValueError("Готовые прогнозы доступны только для исходной базы.")
    x = ds.x
    doc = json.loads((st.ROOT / "bundle/scoring_payload_h14.json").read_text("utf8"))
    y = pd.DataFrame(
        doc["leads_oot"],
        columns=["day", "second", "label", "A", "B", "haval", "transition"],
    )
    m = x[["id", "created", "make"]].copy()
    m["transition"] = transition(x)
    m = m[(m.created >= START) & (m.created < END)].copy()
    m["second"] = (m.created.astype("int64") + 500000000) // 1000000000
    q = m.merge(
        y, on=["second", "transition"], validate="one_to_one", how="left"
    ).set_index("id")
    if (
        len(q) != len(y)
        or q.A.isna().any()
        or not q.haval.eq(q.make.fillna("").str.lower().eq("haval")).all()
        or not q.day.eq((q.created - START).dt.days).all()
    ):
        raise ValueError("Готовые прогнозы неоднозначны или не совпадают с выгрузкой.")
    if not target(x.set_index("id").loc[q.index]).eq(q.label).all():
        raise ValueError("Исходы H14 расходятся.")
    return q


def metrics(y, p):
    from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    k = np.minimum((10 * p).astype(int), 9)
    return dict(
        n=len(y),
        successes=int(y.sum()),
        auc=roc_auc_score(y, p) if np.unique(y).size == 2 else None,
        pr_auc=average_precision_score(y, p) if y.sum() else None,
        brier=brier_score_loss(y, p),
        logloss=log_loss(y, p, labels=[0, 1]),
        ece10=sum(abs((y[k == i] - p[k == i]).sum()) for i in range(10)) / len(p),
    )


def audit(ds):
    q = linked(ds)
    rows = []
    b = []
    for key in "AB":
        for label, m in [("all", q), ("no_transition", q[q.transition == 0])]:
            rows.append(
                dict(
                    source="payload",
                    track=key,
                    sample=label,
                    **metrics(m.label, m[key]),
                )
            )
    for cap in (18, 24, 32):
        d = {}
        for k in ["fifo", "A", "B", "random"]:
            total = selected = ties = 0
            lo = hi = 0
            for _, v in q.groupby("day"):
                n = min(len(v), cap)
                selected += n
                if k == "random":
                    total += n * v.label.mean()
                    continue
                w = v.reset_index().sort_values(
                    ["created", "id"] if k == "fifo" else [k, "created", "id"],
                    ascending=True if k == "fifo" else [False, True, True],
                )
                total += int(w.label.iloc[:n].sum())
                if k != "fifo":
                    edge = w[k].iat[n - 1]
                    tied = w[w[k] == edge]
                    free = n - int((w[k] > edge).sum())
                    sure = int(w.label[w[k] > edge].sum())
                    ties += int(len(tied) > free)
                    lo += sure + max(0, free - (len(tied) - tied.label.sum()))
                    hi += sure + min(free, tied.label.sum())
            b.append(
                dict(
                    cap=cap,
                    method=k,
                    selected=selected,
                    hits=total,
                    coverage=total / q.label.sum(),
                    boundary_ties=ties,
                    min_hits=lo if k in ("A", "B") else total,
                    max_hits=hi if k in ("A", "B") else total,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "reference.csv", index=False)
    pd.DataFrame(b).to_csv(OUT / "batch.csv", index=False)
    audit = dict(
        match=len(q),
        seconds=q.second.nunique(),
        transition=int(q.transition.sum()),
        transition_deals=int(q.label[q.transition == 1].sum()),
        haval=int(q.haval.sum()),
        fields=[
            "zero_based_day",
            "nearest_second_half_up",
            "done14",
            "pA_export",
            "pB_export",
            "haval",
            "missing_to_make",
        ],
        unmatched=0,
    )
    (OUT / "join.json").write_text(json.dumps(audit, indent=2))
    print(audit)
    print(pd.DataFrame(rows).round(5).to_string(index=False))
    print(pd.DataFrame(b).round(4).to_string(index=False))


if __name__ == "__main__":
    from .data import get

    audit(get())
