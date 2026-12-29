"""Isolated worker process: runs one adapter for one audio file.

Run as:  python -m app.core.worker --model-id ID --model-dir DIR --audio WAV \
             --out RESULT.json --work-dir DIR --params JSON [--device cpu|cuda] \
             [--threads N] [--precision auto] [--hf-token TOKEN]

Protocol: progress/error events are written as one JSON object per line on
stdout. All other output from model libraries is redirected to stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

_REAL_STDOUT = sys.stdout


def emit(event: dict) -> None:
    try:
        _REAL_STDOUT.write(json.dumps(event, ensure_ascii=False) + "\n")
        _REAL_STDOUT.flush()
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--params", default="{}")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--precision", default="auto")
    parser.add_argument("--hf-token", default="")
    args = parser.parse_args()

    # Keep stdout clean for the JSON protocol.
    sys.stdout = sys.stderr

    from app.adapters import AdapterError, WorkerContext, get_adapter_class
    from app.core.logbus import get_logger
    from app.core.registry import load_registry

    log = get_logger("worker")
    out_path = Path(args.out)
    started = time.time()
    try:
        registry = load_registry()
        model = registry.get(args.model_id)
        params = json.loads(args.params or "{}")
        # Merge registry defaults with user parameters.
        merged = model.default_params()
        merged.update(params or {})

        threads = max(1, int(args.threads or 4))
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        # Offline execution: weights and tokenizers come only from the local model directory.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        if args.hf_token:
            os.environ["HF_TOKEN"] = args.hf_token
            os.environ["HUGGING_FACE_HUB_TOKEN"] = args.hf_token

        try:
            import torch  # type: ignore

            torch.set_num_threads(threads)
        except Exception:
            torch = None

        device = args.device
        if device == "cuda" and torch is not None:
            if not torch.cuda.is_available():
                device = "cpu"
        elif device == "cuda":
            device = "cpu"

        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        def progress(value: float, message: str = "") -> None:
            emit({"event": "progress", "value": round(float(value), 4), "message": message})

        ctx = WorkerContext(
            model=model, model_dir=Path(args.model_dir), work_dir=work_dir,
            device=device, threads=threads, precision=args.precision,
            hf_token=args.hf_token, params=merged, progress=progress,
        )
        emit({"event": "log", "message": f"worker started: model={model.id} adapter={model.adapter} device={device} threads={threads}"})
        adapter_cls = get_adapter_class(model.adapter)
        adapter = adapter_cls(ctx)
        result = adapter.transcribe(args.audio)
        text = str(result.get("text", "")).strip()
        payload = {
            "ok": True,
            "model_id": model.id,
            "adapter": model.adapter,
            "text": text,
            "raw_text": result.get("text", ""),
            "meta": result.get("meta", {}),
            "device": device,
            "elapsed_sec": round(time.time() - started, 2),
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        emit({"event": "done", "elapsed_sec": payload["elapsed_sec"], "chars": len(text)})
        return 0
    except AdapterError as exc:
        message = str(exc)
    except ModuleNotFoundError as exc:
        message = f"وابستگی موردنیاز در محیط اجرای این مدل نصب نیست: {exc}"
    except Exception as exc:  # noqa: BLE001
        log.error("worker failure: %s\n%s", exc, traceback.format_exc())
        message = f"{type(exc).__name__}: {exc}"
    payload = {"ok": False, "error": message, "model_id": args.model_id}
    try:
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    emit({"event": "error", "message": message})
    return 1


if __name__ == "__main__":
    sys.exit(main())
