from datetime import datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import storage as s

D = pd.Timedelta(days=1)
COLUMNS = {
    "order_num": "id",
    "client_id": "client",
    "created_dttm": "created",
    "completed_dttm": "done",
    "canceled_dttm": "cancel",
    "wo_employee_group_name": "group",
    "order_make_code": "make",
    "order_model_code": "model",
}
HIST = {
    "43e61fb798e103e12184f3f012f8d12d68cad2490f3ff7bf4d4ab682789d30ed",
    "5467d1dd1b6d63db8fc3174f5648ba9ab9365d9565db7972176b87e9e338a7a9",
    "82a96f547bcbd1933e635ff3332ea1f78b9a2770cdad3949252a6bcb3921a6fc",
}


def day(t):
    return pd.Timestamp(t).strftime("%Y-%m-%d")


def read(raw, name):
    fmt = Path(name).suffix.lower()
    if not raw or len(raw) > 64 * 1024 * 1024:
        raise ValueError("Выберите непустой файл до 64 МБ.")
    if fmt not in (".xlsx", ".parquet", ".csv", ".json"):
        raise ValueError("Нужен XLSX, CSV или Parquet.")
    try:
        f = BytesIO(raw)
        if fmt == ".xlsx":
            with ZipFile(f) as z:
                if sum(i.file_size for i in z.infolist()) > 240 * 1024**2:
                    raise ValueError()
            f.seek(0)
            return pd.read_excel(f, dtype=object)
        if fmt == ".parquet":
            import pyarrow.parquet as pq

            m = pq.ParquetFile(f).metadata
            if (
                m.num_rows > 500000
                or sum(m.row_group(i).total_byte_size for i in range(m.num_row_groups))
                > 480 * 1024**2
            ):
                raise ValueError()
            f.seek(0)
            return pd.read_parquet(f)
        if fmt == ".json":
            import json

            rows = json.loads(raw.decode("utf-8-sig"))
            if isinstance(rows, dict):
                rows = rows["rows"]
            return pd.DataFrame(rows)
        try:
            t = raw.decode("utf-8-sig")
        except UnicodeError:
            t = raw.decode("cp1251")
        import io

        first = t.splitlines()[0]
        sep = max(",;\t", key=first.count)
        return pd.read_csv(
            io.StringIO(t), sep=sep, dtype=str, keep_default_na=False, na_values=[""]
        )
    except Exception as e:
        raise ValueError(
            "Не удалось прочитать таблицу. Проверьте размер, формат и заголовок."
        ) from e


def timestamps(series, key):
    raw = series.astype("string").str.strip().replace("", pd.NA)
    x = pd.to_datetime(raw, format="mixed", dayfirst=False, errors="coerce")
    ru = raw.str.match(r"^\d{2}[./]\d{2}[./]\d{4}", na=False)
    if ru.any():
        x.loc[ru] = pd.to_datetime(
            raw[ru], format="mixed", dayfirst=True, errors="coerce"
        )
    if (
        not pd.api.types.is_datetime64_any_dtype(x)
        or x.dt.tz is not None
        or (x.isna() & raw.notna()).any()
        or (x.dt.year.lt(1990) | x.dt.year.gt(2100)).any()
    ):
        raise ValueError(
            "Проверьте "
            + key
            + " — нужна локальная дата без часового пояса, например 2026-08-03 09:15."
        )
    return x.astype("datetime64[ns]")


def normalize(data, name, raw=b"", through=None):
    if data.columns.duplicated().any():
        raise ValueError("Повторяются столбцы.")
    if data.empty or len(data) > 500000:
        raise ValueError("Допустимо от 1 до 500 000 строк.")
    data = data.copy()
    data.columns = [COLUMNS.get(str(k).strip(), str(k).strip()) for k in data]
    if not data.columns.is_unique:
        raise ValueError("Столбцы дублируются после сопоставления имён.")
    if "created" not in data:
        raise ValueError("Нет времени подачи created_dttm или created.")
    warnings = []
    provided = list(data.columns)
    x = data.reset_index(drop=True)
    if "id" not in x:
        if x.duplicated().any():
            raise ValueError("Повторены полные строки без идентификатора.")
        x["id"] = ["row-" + str(i + 1) for i in range(len(x))]
        warnings.append("Временные номера строк. Внешний скоринг по номерам отключён.")
    for k in ("id", "group", "make", "model", "client"):
        if k not in x:
            x[k] = None
        x[k] = x[k].astype("string").str.strip().replace("", pd.NA)
    if x.id.isna().any() or x.id.duplicated().any():
        raise ValueError("Номера заявок должны быть непустыми и уникальными.")
    x["group"] = (
        x.group.str.replace(
            r"(?i)^(?:управление|уп|group|группа)\s*(?:группа)?\s*№?\s*", "", regex=True
        )
        .str.replace(r"^(\d+)\.0$", r"\1", regex=True)
        .fillna("Без кода")
    )
    if x.group.nunique() > 100 or x.group.eq("*").any():
        raise ValueError(
            "Проверьте код УП. Ожидается не более 100 управлений, символ * зарезервирован."
        )
    for k in ("created", "done", "cancel"):
        if k not in x:
            x[k] = pd.NaT
            warnings.append("Нет " + k + ". Итоги открытого запаса неполны.")
        x[k] = timestamps(x[k], k)
    if x.created.isna().any():
        raise ValueError("Время подачи обязательно в каждой строке.")
    if (
        (x.done.notna() & x.cancel.notna())
        | (x.done < x.created)
        | (x.cancel < x.created)
    ).any():
        raise ValueError("Два исхода в одной заявке либо исход раньше подачи.")
    for k in x.columns.difference(list(COLUMNS.values())):
        if x[k].dtype == "object":
            x[k] = x[k].astype("string")
    if x.client.isna().any():
        warnings.append("Повторность рассчитана только для известных кодов клиентов.")
    if x.group.eq("Без кода").any():
        warnings.append("Есть заявки без кода управления.")
    if not all(k in provided for k in ("make", "model")):
        warnings.append("Нет полного набора автомобильных полей.")
    first = x.created.min().normalize()
    last = x[["created", "cancel", "done"]].max().max().normalize()
    if through is None and s.digest(raw) in HIST:
        through = "2026-11-05"
    if through is None:
        warnings.append(
            "Последний день принят по крайней отметке. Проверьте полноту последнего дня."
        )
    if through and not 1990 <= pd.Timestamp(through).year <= 2100:
        raise ValueError("Проверьте год окончания периода.")
    end = pd.Timestamp(through).normalize() + D if through else last + D
    if (
        end < pd.Timestamp("1990-01-01")
        or end > pd.Timestamp("2101-01-01")
        or end <= first
        or end - first > 5000 * D
        or end > last + 730 * D
    ):
        raise ValueError("Проверьте границы наблюдения. Допустимо до 5 000 дней.")
    x = x[x.created < end].sort_values(["created", "id"]).copy().reset_index(drop=True)
    for k in ("done", "cancel"):
        x[k] = x[k].where(x[k] < end)
    if len(x) < len(data):
        warnings.append(f"За границей периода остались {len(data) - len(x)} подач.")
    x["exit"] = x.done.fillna(x.cancel)
    x["due"] = (x.created + 365 * D - pd.Timedelta(hours=2)).dt.ceil(
        "D"
    ) + pd.Timedelta(hours=2)
    x["night"] = x.cancel.ge(x.due) & x.cancel.lt(x.due + pd.Timedelta(seconds=10))
    x["repeat"] = x.client.notna() & x.client.duplicated()
    x["blank"] = x.make.isna() & x.model.isna()
    x["age"] = (x.exit - x.created) / D
    info = dict(
        name=Path(name).name,
        rows=len(x),
        first=day(first),
        through=day(end - D),
        end=day(end),
        fields=provided,
        groups=sorted(x.group.unique().tolist()),
        warnings=warnings,
        reference=s.digest(raw)
        == "43e61fb798e103e12184f3f012f8d12d68cad2490f3ff7bf4d4ab682789d30ed"
        and day(end) == "2026-11-06",
        raw_rows=len(data),
        raw_clients=int(data.client.nunique()) if "client" in data else None,
        clients=int(x.client.nunique()),
        days=(end - first).days,
        cancellations=int(x.cancel.notna().sum()),
        completed=int(x.done.notna().sum()),
        opened=int(x.exit.isna().sum()),
        updated=datetime.now().isoformat(timespec="seconds"),
        key=s.digest(raw + str(end).encode() + b"/2.1h14"),
        missing={k: int(x[k].isna().sum()) for k in COLUMNS.values()},
    )
    return x, info


class Dataset:
    def __init__(self, x, meta):
        self.x = x
        self.info = meta
        self.a = pd.Timestamp(meta["first"])
        self.b = pd.Timestamp(meta["end"])
        self.frames = {}

    def subset(self, g):
        if g != "*" and g not in self.info["groups"]:
            raise ValueError("Неизвестное управление.")
        return self.x if g == "*" else self.x.loc[self.x.group == g]


current = None


def activate(raw=None, name="", through=None):
    global current
    if raw is not None and Path(name).suffix.lower() == ".json":
        raise ValueError("Для заявок нужны CSV, XLSX или Parquet.")
    if raw is None:
        import json

        bundle = s.ROOT / "bundle"
        m = json.loads((bundle / "info.json").read_text("utf8"))
        x = pd.read_parquet(bundle / "history.parquet")
    else:
        x, m = normalize(read(raw, name), name, raw, through)
    s.store(x, raw, m)
    current = Dataset(x, m)
    return current


def get():
    global current
    if current is None:
        m = s.state("active")
        if not m:
            return activate()
        current = Dataset(
            pd.read_parquet(s.HOME / "processed" / (m["key"] + ".parquet")), m
        )
    return current
