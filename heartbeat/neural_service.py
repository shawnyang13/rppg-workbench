"""Isolated open-rppg process. JSON lines in/out; model diagnostics go to stderr.

Run by .venv-neural, not the Qt/MediaPipe interpreter. All inference is local.
"""
import contextlib
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def send(value):
    print(json.dumps(value, ensure_ascii=True, allow_nan=False), flush=True)


def main():
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import numpy as np
            import rppg
            import keras
            # The upstream module defaults to mixed_float16. CPU inference with
            # these weights can overflow; create all layers in float32 instead.
            keras.mixed_precision.set_global_policy("float32")
            model_name = sys.argv[1]
            model = rppg.Model(model_name)
            model.face_detection_threads = 1
            model.face_resampling_threads = 2
            weights = Path(rppg.__file__).parent / "weights" / f"{model_name}.weights.h5"
            weight_hash = hashlib.sha256(weights.read_bytes()).hexdigest() if weights.exists() else None
            metadata = {"model": model_name, "package": "open-rppg", "version": version("open-rppg"),
                        "input": list(model.input), "fps": float(model.fps), "backend": "jax-cpu",
                        "weights_sha256": weight_hash, "training_source": model_name.split('.')[-1],
                        "precision": "float32",
                        "implementation": "open-rppg port; not an official-paper reproduction",
                        "input_color": "RGB", "temporal_resampling": "nearest frame on uniform model time grid"}
        send({"ready": metadata})
        if "--check" in sys.argv[2:]:
            return
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        send({"error": f"神经网络加载失败: {exc}"})
        raise SystemExit(1)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("stop"):
                break
            started = time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr):
                with np.load(request["input"], allow_pickle=False) as data:
                    frames = data["faces"]
                    timestamps = data["timestamps"]
                if len(frames) < 2 or np.any(np.diff(timestamps) <= 0):
                    raise ValueError("输入时间戳必须严格递增")
                grid = np.arange(timestamps[0], timestamps[-1] + 1e-6, 1 / model.fps)
                right = np.searchsorted(timestamps, grid).clip(1, len(timestamps) - 1)
                indexes = np.where(grid - timestamps[right - 1] <= timestamps[right] - grid, right - 1, right)
                native = model.process_faces_tensor(frames[indexes], fps=model.fps)
                raw, times = model.bvp(raw=True)
                raw, times = np.asarray(raw, float), np.asarray(times, float)
                if len(raw) < 60 or len(raw) != len(times) or not np.isfinite(raw).all():
                    raise RuntimeError(f"模型波形无效: samples={len(raw)}, timestamps={len(times)}, finite={np.isfinite(raw).sum()}")
                np.savez(request["output"], raw_bvp=raw, timestamps=times + timestamps[0],
                         input_grid=grid, source_frame_indices=indexes)
                native_bpm = native.get("hr") if native else None
                if native_bpm is not None and not np.isfinite(native_bpm):
                    native_bpm = None
                result = {"output": request["output"], "native_bpm": native_bpm,
                          "inference_ms": (time.perf_counter() - started) * 1000,
                          "window_start": float(timestamps[0]), "window_end": float(timestamps[-1]),
                          "metadata": metadata}
            send(result)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            send({"error": f"神经网络推理失败: {exc}"})


if __name__ == "__main__":
    main()
