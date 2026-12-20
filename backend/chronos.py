"""Offline Chronos-Bolt adapter. Never resolves a Hub identifier."""

import json, threading
from functools import wraps

_model_lock = threading.RLock()


def locked(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        with _model_lock:
            return fn(*args, **kwargs)

    return call


import os
from importlib.util import find_spec

import numpy as np
from fastapi import HTTPException

from .storage import ROOT


class Chronos:
    def __init__(self):
        self.path = ROOT / "models/chronos"
        self.pipe = None
        self.error = None

    def get_model_info(self):
        try:
            c = json.loads((self.path / "proper.json").read_text("utf-8"))
            assert c["version"] and c.get("device", "cpu") in ("cpu", "cuda")

            if os.environ.get("PROPER_DEVICE") == "cuda":
                c["device"] = "cuda"
            ok = (
                (self.path / "config.json").is_file()
                and any(self.path.glob("*.safetensors"))
                and bool(find_spec("chronos") and find_spec("torch"))
            )
        except Exception:
            ok = False
            c = {}
        return dict(
            name="Chronos-Bolt-Small",
            available=bool(ok and not self.error),
            version=c.get("version"),
            loaded=self.pipe is not None,
            until=c.get("trained_until"),
            device=c.get("device", "cpu"),
            error=self.error
            or (
                None
                if ok
                else "Модель не подключена. Нужны локальные веса, config.json, proper.json и ML-зависимости."
            ),
        )

    def is_available(self):
        return self.get_model_info()["available"]

    @locked
    def load_model(self):
        if not self.is_available():
            raise HTTPException(409, self.get_model_info()["error"])
        if self.pipe is None:
            try:
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                import torch

                torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
                from chronos import ChronosBoltPipeline

                if (
                    self.get_model_info()["device"] == "cuda"
                    and not torch.cuda.is_available()
                ):
                    raise ValueError("CUDA unavailable")
                import hashlib

                with open(self.path / "model.safetensors", "rb") as fp:
                    if (
                        hashlib.file_digest(fp, "sha256").hexdigest()
                        != json.loads((self.path / "proper.json").read_text())["sha256"]
                    ):
                        raise ValueError("Hash mismatch")

                self.pipe = ChronosBoltPipeline.from_pretrained(
                    str(self.path),
                    device_map=self.get_model_info()["device"],
                    local_files_only=True,
                    trust_remote_code=False,
                )
            except Exception as e:
                import traceback

                traceback.print_exc()
                self.error = (
                    "Не удалось загрузить Chronos. Проверьте версию, файлы и устройство. "
                    + type(e).__name__
                )
                raise HTTPException(409, self.error) from e
        return self.pipe

    @locked
    def batch(self, windows, h):
        pipeline = self.load_model()
        import torch

        values = []
        for i in range(0, len(windows), 48):
            X = torch.as_tensor(np.array(windows[i : i + 48], dtype=np.float32))
            with torch.inference_mode():
                q, _ = pipeline.predict_quantiles(
                    X, prediction_length=h, quantile_levels=[0.1, 0.5, 0.9]
                )
            q = q.detach().cpu().numpy()
            if q.shape != (len(X), h, 3) or not np.isfinite(q).all():
                raise ValueError("Повреждён ответ Chronos.")
            values.append(q)
        return np.concatenate(values)

    def prepare_timeseries(self, x):
        a = np.asarray(x, dtype="float32")
        if a.ndim != 1 or len(a) < 7 or not np.isfinite(a).all():
            raise ValueError("Chronos требует непрерывный ряд не короче недели.")
        return a

    @locked
    def predict_quantiles(self, x, h, levels=(0.1, 0.5, 0.9)):
        p = self.load_model()
        a = self.prepare_timeseries(x)
        try:
            import torch

            q, mean = p.predict_quantiles(
                torch.tensor(a), prediction_length=h, quantile_levels=list(levels)
            )
            q = q.detach().cpu().numpy()[0]
            if q.shape != (h, len(levels)) or not np.isfinite(q).all():
                raise ValueError()
            return q
        except Exception as e:
            raise HTTPException(
                422, "Проверьте версию интерфейса predict_quantiles и длину ряда."
            ) from e

    def predict(self, x, h):
        return self.predict_quantiles(x, h)[:, 1]


chronos = Chronos()
