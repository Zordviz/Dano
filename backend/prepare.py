from . import storage as st
import json

from . import data


def prepare():
    folder = st.ROOT / "bundle"
    raw = (folder / "TAuto.xlsx").read_bytes()
    x, m = data.normalize(
        data.read(raw, "TAuto.xlsx"), "Т-Авто.xlsx", raw, "2026-11-05"
    )
    print({k: v for k, v in m.items() if k not in ["missing", "fields", "key"]})
    if not m["reference"]:
        raise ValueError(
            "Восстановление только для исходного XLSX. "
        )
    x.to_parquet(folder / "history.parquet", index=False)
    (folder / "info.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    prepare()
