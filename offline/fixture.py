from backend.data import np, pd, normalize, D


def demo():
    gen = np.random.default_rng(17)
    n = 17000
    b = pd.Timestamp("2025-07-01") + pd.to_timedelta(
        gen.integers(1, 493 * 86400, n), unit="s"
    )
    g = gen.choice([1, 2, 3, 4, 5, 6], n, p=[0.13, 0.14, 0.14, 0.13, 0.10, 0.36])
    v = gen.random(n)
    e = b + pd.to_timedelta(gen.gamma(0.57, 16, n) + 0.05, unit="D")
    x = pd.DataFrame(
        dict(
            id=["D%05d" % j for j in range(n)],
            created=b,
            group=g,
            client=gen.integers(1, 60000, n),
            make=gen.choice(["A", "B", "C", None], n),
        )
    )
    x["model"] = x.make.map({"A": "01", "B": "02", "C": "03"})
    x["done"] = pd.Series(e).where(v < 0.13)
    x["cancel"] = pd.Series(e).where(v >= 0.13)
    mask = v > 0.974
    x.loc[mask, "cancel"] = (
        x.loc[mask, "created"] + 365 * D - pd.Timedelta(hours=2)
    ).dt.ceil("D") + pd.Timedelta(hours=2, seconds=3)
    return normalize(x, "Учебный пример · синтетические данные", through="2026-11-05")
