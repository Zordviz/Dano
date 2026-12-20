"""Local spreadsheet-friendly UTF-8 output, neutralise formula-like text."""

import csv
import io

from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field


class Export(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    title: str = Field(pattern="^[a-zA-Z0-9_-]{1,50}$")
    headers: list[str] = Field(min_length=1, max_length=120)
    rows: list[list[str | int | float | None]] = Field(max_length=100000)


def cell(v):
    if isinstance(v, str) and v.lstrip().startswith(("=", "-", "+", "@")):
        return "'" + v
    return str(v).replace(".", ",") if isinstance(v, float) else v


def render(p):
    buf = io.StringIO(newline="")
    w = csv.writer(buf, delimiter=";", quoting=csv.QUOTE_ALL)
    for row in [p.headers, *p.rows]:
        if len(row) != len(p.headers):
            raise ValueError("Не совпадает число полей CSV.")
        w.writerow(map(cell, row))
    return Response(
        buf.getvalue().encode("utf-8-sig"),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{p.title}.csv"'},
    )
