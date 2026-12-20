"""Historical-only reproduction in an isolated session. Close the running server first."""

import json
from . import storage as st
from . import data
from . import experiment
from . import h14
from . import prepare
from . import reference
from . import rolling


def main():
    prepare.prepare()
    root = st.ROOT / "bundle"
    ds = data.Dataset(
        data.pd.read_parquet(root / "history.parquet"),
        json.loads((root / "info.json").read_text("utf8")),
    )
    reference.audit(ds)
    h14.audit(ds)
    rolling.measure(ds)
    experiment.experiment(ds)
    from .diagnostics import run

    run(ds)
    st.clear()


if __name__ == "__main__":
    main()
