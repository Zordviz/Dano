"""Isolated functional checks, including inference on the packaged historical dataset."""

import csv
import io
import os
import tempfile
import unittest

from backend import analytics, data, economics, forecast, planning, scoring, simulation

tmp = tempfile.TemporaryDirectory()
os.environ["PROPER_DATA"] = tmp.name

from backend import (
    storage,
)
from backend.data import D, pd
from backend.export import Export, render


def ds_of(x, through=None):
    return data.Dataset(
        *data.normalize(pd.DataFrame(x), "cases.csv", b"cases", through)
    )


def cases():
    return dict(
        id=["a", "b", "c", "d"],
        group=["УП Группа 6"] * 4,
        created=[
            "2026-01-01 10:00",
            "2026-01-01 12:00",
            "2026-01-02 08:00",
            "2026-01-03 17:00",
        ],
        client=["1", "1", "2", "3"],
        done=["2026-01-12", None, "2026-01-03", None],
        cancel=[None, None, None, None],
        make=["A", None, None, "D"],
        model=["1", None, None, None],
    )


class Checks(unittest.TestCase):
    def test_01_import(self):
        base = pd.DataFrame(cases()).rename(
            columns={"id": "order_num", "created": "created_dttm"}
        )
        for kind in ["csv", "xlsx", "parquet"]:
            b = io.BytesIO()
            getattr(base, "to_" + ("excel" if kind == "xlsx" else kind))(b, index=False)
            ds = data.activate(b.getvalue(), "cases." + kind)
            self.assertEqual(ds.info["groups"], ["6"])
            self.assertEqual(int(ds.x.repeat.sum()), 1)
            data.current = None
            self.assertEqual(len(data.get().x), 4)
        before = data.get().info["key"]
        for x in [
            b"",
            b"id,created\n1,x\n",
            b"id,created\n1,2026-02-10\n1,2026-02-10\n",
            b"no,id\na,b\n",
            b"created,done\n2026-01-11,2026-01-03\n",
            b"created,done,cancel\n2026-01-01,2026-01-02,2026-01-03\n",
        ]:
            with self.assertRaises(ValueError):
                data.activate(x, "bad.csv")
            self.assertEqual(data.get().info["key"], before)

    def test_02_sparse(self):
        ds = ds_of(dict(created=["2026-02-10 08:00"]))
        self.assertEqual(
            analytics.analyze(ds, "*", None, 7, 14, 10, True)["current"], 1
        )
        self.assertIsNone(
            simulation.simulate(
                ds,
                simulation.Scenario(
                    start="2026-02-10", end="2026-02-10", source="fifo"
                ),
            )["strategies"]["S1"]["success"]
        )
        with self.assertRaises(ValueError):
            scoring.upload(ds, b"[]", "a.json", "A")
        self.assertIsNone(
            forecast.run(ds, forecast.Params(h=1, method="last"))["days"][0][2]
        )

    def test_03_balance(self):
        ds = ds_of(cases(), "2026-03-01")
        for i in range(1, 24):
            rows = analytics.analyze(ds, "*", ds.a + i * D, 7, 3, 10, False)["move"]
            for a, b, c, d, e, f, g, h in rows:
                self.assertEqual((a + b - c - d - e + f, g - a), (g, h))

    def test_04_future_invariance(self):
        ds = data.Dataset(*__import__("offline.fixture",fromlist=["demo"]).demo())
        t = ds.b - 60 * D
        past = ds.x[ds.x.created < t].copy()
        for c in ["cancel", "done", "exit"]:
            past[c] = past[c].where(past[c] < t)
        short = data.Dataset(past, dict(ds.info, end=data.day(t)))
        for h in [1, 3, 7, 14, 30]:
            for name in [
                "total",
                "incoming",
                "fresh",
                "d350",
                "ordinary",
                "done",
                "night",
            ]:

                def check(d):
                    return forecast.classic(d, "*", h, name)[1]

                full = check(ds)
                for k, v in check(short).items():
                    self.assertAlmostEqual(v.loc[t], full[k].loc[t], msg=(h, name, k))
        p = forecast.Params(at=t.date(), h=7, method="balance14", target="total")
        for j in [1, 3, 4]:
            self.assertEqual(
                forecast.run(short, p)["days"][-1][j],
                forecast.run(ds, p)["days"][-1][j],
            )

    def test_11_export(self):
        r = render(Export(title="test", headers=["id", "value"], rows=[["=1", 0.2]]))
        v = list(csv.reader(io.StringIO(r.body.decode("utf-8-sig")), delimiter=";"))
        self.assertEqual(v[1], ["'=1", "0,2"])

    def test_12_cache(self):
        storage.clear()
        self.assertEqual(
            storage.cached(["a"], lambda: 1), storage.cached(["a"], lambda: 2)
        )
        storage.clear()
        self.assertEqual(storage.cached(["a"], lambda: 3), 3)

    def test_13_reference(self):
        src = storage.ROOT / "bundle" / "TAuto.xlsx"
        ds = data.activate(src.read_bytes(), src.name, "2026-11-05")
        r = analytics.analyze(ds, "*", None, 5000, 14, 10, True)
        self.assertEqual(
            [r["matched"], r["due"], len(r["series"]), len(r["flags"])],
            [110, 110, 7, 11],
        )
        self.assertEqual(r["paths"][1:], [417, 414])
        self.assertEqual(r["series"][0][2:4], [12, 31.966])
        self.assertEqual(
            analytics.analyze(ds, "*", "2026-08-17", 7, 14, 10, False)["move"],
            [[236, 353, 237, 0, 27, -58, 267, 31], [337, 0, 44, 11, 43, 58, 297, -40]],
        )
        a = forecast.run(
            ds, forecast.Params(at="2026-10-30", period=89, target="total")
        )
        v = {r[0]: round(r[4], 2) if r[4] != None else None for r in a["metrics"]}
        self.assertEqual(
            [v[k] for k in ["last", "balance14", "balance56", "no_rule"]],
            [40.97, 37.76, 46.58, 52.44],
        )


class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = data.activate()
        cls.p = simulation.Scenario(start="2026-08-03", end="2026-10-22")

    def test_join(self):
        from backend.reference import linked

        q = linked(self.ds)
        self.assertEqual(
            (
                len(q),
                q.second.nunique(),
                q.label.sum(),
                q.transition.sum(),
                q[q.transition == 1].label.sum(),
            ),
            (3805, 3804, 315, 297, 182),
        )

    def test_shap_and_time(self):
        from backend.h14 import adapters
        from backend.features import build
        import numpy as np

        t = pd.Timestamp("2026-09-01")
        x = self.ds.x.query("created<@t").copy()
        for c in ["cancel", "done", "exit"]:
            x[c] = x[c].where(x[c] < t)
        x["night"] = x.night & x.cancel.notna()
        x["age"] = (x.exit - x.created) / D
        d = data.Dataset(x, dict(self.ds.info, reference=False, end=data.day(t)))
        pd.testing.assert_frame_equal(
            build(self.ds).loc[x.id], build(d), check_dtype=False
        )
        for c in adapters.values():
            r = x.tail(1)
            p = list(c.score_applications(d, r).values())[0]
            s = c.explain_prediction(d, r)
            self.assertAlmostEqual(
                float(np.log(p / (1 - p))),
                s["base"] + sum(s["contributions"].values()),
                places=6,
            )
            self.assertAlmostEqual(
                p, list(c.score_applications(self.ds, r).values())[0]
            )
        from backend.rolling import daily

        o = pd.DatetimeIndex([t])
        u, v = daily(self.ds, "*", o)
        w, z = daily(d, "*", o)
        for name in u:
            np.testing.assert_allclose(u[name], w[name], atol=0.0001)
            np.testing.assert_allclose(v[name], z[name], atol=0.0001)
        base = analytics.panels(d, "*")[0].total.iloc[-1]
        np.testing.assert_allclose(
            base
            + np.cumsum(z["incoming"] - z["ordinary"] - z["done"] - z["night"], axis=1),
            z["total"],
            atol=1e-5,
        )
        assert (z["fresh"] <= z["total"]).all()

    def test_caps(self):
        self.assertEqual(planning.staffing(4, 8, 0.75, 60), 24)
        for m in [0, 1, 12, 70, 83, 84]:
            for w in [[0] * 7, [0, 10, 12, 100, 1, 0, 3]]:
                h = planning.bounded(m, w, 0, 12)
                assert sum(h) == m and 0 <= min(h) <= max(h) <= 12
        with self.assertRaises(ValueError):
            planning.bounded(85, [0] * 7, 0, 12)

    def test_deadline(self):
        c = dict(
            n=1,
            a=[0, 100, 50000],
            z=[46800, 50000, 90000],
            days=[0] * 3,
            ids=list("abc"),
            y=[1, 0, 1],
            complete=True,
        )
        r = simulation.play(c, self.p, [1], [5, 2, 9], True)
        assert r["selected_ids"] == ["b"] and r["closed"] == 1 and r["pending"] == 1
        c["y"] = [0, 1, 0]
        assert simulation.play(c, self.p, [1], [5, 2, 9], True)["selected_ids"] == ["b"]

    def test_rescore(self):
        for src in ["reference", "model"]:
            p = self.p.model_copy(update=dict(source=src))
            d = simulation.prepare(self.ds, p)
            a = simulation.compare(d, p, 1944)
            self.assertEqual([a[k]["hits"] for k in ("S1", "S6")], [293, 262])
            for item in a.values():
                self.assertEqual(item["selected"] + item["idle"], 1944)
                self.assertEqual(len(set(item["selected_ids"])), item["selected"])
                self.assertEqual(
                    sum(item[k] for k in ["selected", "expired", "closed", "pending"]),
                    3805,
                )
            r = simulation.compare(d, p.model_copy(update=dict(batch=True)), 1944)
            self.assertEqual(
                [r[k]["hits"] for k in ("S1", "S4", "B")],
                [163, 223, 276] if src == "reference" else [163, 220, 266],
            )

    def test_new(self):
        from backend.rolling import TARGETS

        for k in TARGETS:
            name = "hybrid" if k != "incoming" else "blend"
            a, b = [
                forecast.run(
                    self.ds,
                    forecast.Params(method=name, target=k, h=7, period=3, refresh=live),
                )
                for live in (False, True)
            ]
            self.assertAlmostEqual(a["days"][-1][1], b["days"][-1][1], delta=0.005)
            self.assertIsNone(b["days"][-1][2])
            self.assertTrue(all(t[-1] is None for t in b["plan"]))

    def test_economic(self):
        p = economics.Economics(
            **self.p.model_dump(),
            strategy="S6",
            margin=100,
            cost=50,
            opex=10,
            effect=0.5,
        )
        r = dict(
            strategies={"S6": dict(slots=1944, hits=12), "S1": dict(hits=10)}, days=81
        )
        x = economics.scenario(p, r)
        assert x["threshold"] == 0.3 and x["net"] == 40
        r["strategies"]["S6"]["hits"] = 7
        assert economics.scenario(p, r)["threshold"] is None

    def test_budget(self):
        from backend.live import weekplans
        from backend.reference import START
        import numpy as np

        a, b = [weekplans(self.ds, "*", START, 81, True, r)[0] for r in (False, True)]
        np.testing.assert_allclose(a["hybrid"], b["hybrid"], atol=0.001)
        for v in a.values():
            z = simulation.schedule(self.p, v, 1944)
            assert sum(z[-4:]) == 96 and all(
                sum(z[j : j + 7]) == 168 for j in range(0, 77, 7)
            )

