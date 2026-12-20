"""Local check called by install.bat. All model loading is offline."""

import sys, struct, importlib, hashlib, json
from .storage import ROOT


def check():
    if sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
        raise RuntimeError("Требуется 64-разрядный Python 3.12.")
    for mod in "fastapi uvicorn pandas numpy scipy pyarrow openpyxl catboost sklearn torch chronos transformers accelerate multipart app".split():
        x = importlib.import_module(mod)
        print(mod, getattr(x, "__version__", "OK"))
    from .chronos import chronos
    from .h14 import adapters
    from .data import Dataset, pd

    m = ROOT / "bundle"
    for line in (ROOT / "config/assets.sha256").read_text("utf8").splitlines():
        digest, file = line.split("  ")
        with (ROOT / file).open("rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != digest:
                raise ValueError("Файл изменён. Восстановите " + file)
    ds = Dataset(
        pd.read_parquet(m / "history.parquet"),
        json.loads((m / "info.json").read_text("utf8")),
    )
    assert len(ds.x) == 28736 and ds.info["reference"]
    from .analytics import panels

    for tr, a in adapters.items():
        probe = a.score_applications(ds, ds.x.tail(2))
        assert len(probe) == 2 and all(0 <= p <= 1 for p in probe.values())
        print("Track", tr, "OK")
    pred = chronos.predict(panels(ds, "*")[0].incoming.tail(128), 7)
    assert len(pred) == 7
    print("Chronos ·", chronos.get_model_info()["device"], "OK")


if __name__ == "__main__":
    check()
