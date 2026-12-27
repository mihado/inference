# VieNeu v3 Turbo (Vietnamese) on its own PyTorch runtime. It is not supported
# by vLLM-Omni, and the SDK's OpenAI-compatible server does not expose the
# per-request controls this stack needs (reference audio + denoise per request,
# seed, many texts/takes per call), so this is a thin FastAPI wrapper around
# Vieneu.infer_batch. No tei.backend label: the router cannot route speech.
#
# Run one batch at a time on one GPU; CPU threads are capped by the compose
# environment and the GPU memory budget by VIENEU_GPU_MEMORY_FRACTION.
import base64
import binascii
import io
import os
import secrets
import tempfile
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf
import torch

import stack_service

MODEL_ID = os.environ.get("MODEL_VIENEU", "vieneu-v3-turbo")
MAX_TEXTS = int(os.environ.get("VIENEU_MAX_TEXTS", "64"))
MAX_TAKES = int(os.environ.get("VIENEU_MAX_TAKES", "16"))
MAX_REF_CHARS = 25_000_000
SAMPLE_RATE = 48000
DEFAULT_TEMPERATURE = 0.8

model = None
# One checkpoint, one batch at a time: infer_batch owns a CUDA graph and a
# per-token torch RNG; serializing keeps a request's seed deterministic.
MODEL_LOCK = threading.Lock()


def _decode_ref(url: str):
    header, separator, payload = url.partition(",")
    if not url.startswith("data:") or separator == "" or ";base64" not in header:
        return None, "Only base64 'data:' URLs are accepted for 'ref_audio'."
    if len(payload) > MAX_REF_CHARS:
        return None, "The reference audio exceeds %d base64 characters." % MAX_REF_CHARS
    try:
        return base64.b64decode(payload, validate=True), None
    except (binascii.Error, ValueError):
        return None, "The reference audio payload is not valid base64."


def _load():
    global model
    threads = int(os.environ.get("OMP_NUM_THREADS", "2"))
    torch.set_num_threads(max(1, threads))
    fraction = float(os.environ.get("VIENEU_GPU_MEMORY_FRACTION", "0.35"))
    if torch.cuda.is_available() and fraction > 0:
        torch.cuda.set_per_process_memory_fraction(min(1.0, fraction))
    from vieneu import Vieneu

    device = os.environ.get("VIENEU_DEVICE", "cuda")
    dtype = os.environ.get("VIENEU_DTYPE", "float32")
    print("[vieneu] loading %s (%s, %s) ..." % (MODEL_ID, device, dtype), flush=True)
    model = Vieneu(device=device, dtype=dtype)
    with MODEL_LOCK:
        torch.manual_seed(0)
        model.infer_batch(["Xin chào."], denoise=False, temperature=DEFAULT_TEMPERATURE)
    print("[vieneu] ready on %s" % device, flush=True)


app = stack_service.make_app(_load, "vieneu-load")


@app.get("/info")
def info():
    return stack_service.info_response(
        loaded=model is not None,
        model_id=MODEL_ID,
        max_client_batch_size=MAX_TEXTS,
        extra=lambda: {
            "sample_rate": SAMPLE_RATE,
            "max_takes": MAX_TAKES,
            "paths": ["/speak"],
        },
    )


@app.get("/voices")
def voices():
    if model is None:
        return stack_service.error(503, "the model is still loading", "model_loading")
    return {
        "default": getattr(model, "_default_voice", None),
        "voices": [name for _, name in model.list_preset_voices()],
    }


def _numbers(value: Any, default: float, lo: float, hi: float) -> Optional[List[float]]:
    if value is None:
        return [default]
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        value = [value]
    if not isinstance(value, list) or not value:
        return None
    out: List[float] = []
    for number in value:
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            return None
        number = float(number)
        if not np.isfinite(number) or number < lo or number > hi:
            return None
        out.append(number)
    return out


@app.post("/speak")
def speak(body: Dict[str, Any]):
    if model is None:
        return stack_service.error(503, "the model is still loading", "model_loading")
    err = stack_service.check_model_match(body, MODEL_ID)
    if err is not None:
        return err

    texts = body.get("texts")
    if isinstance(texts, str):
        texts = [texts]
    if (
        not isinstance(texts, list)
        or not texts
        or len(texts) > MAX_TEXTS
        or any(not isinstance(t, str) or not t.strip() for t in texts)
    ):
        return stack_service.error(
            400,
            "'texts' must be a non-empty array of non-empty strings (at most %d)." % MAX_TEXTS,
            "invalid_request_error",
        )

    takes = body.get("takes", 1)
    if isinstance(takes, bool) or not isinstance(takes, int) or takes < 1 or takes > MAX_TAKES:
        return stack_service.error(
            400, "'takes' must be an integer from 1 to %d." % MAX_TAKES, "invalid_request_error"
        )

    temperatures = _numbers(body.get("temperature"), DEFAULT_TEMPERATURE, 0.0, 2.0)
    if temperatures is None:
        return stack_service.error(
            400, "'temperature' must be a number or array of numbers in [0, 2].", "invalid_request_error"
        )

    seed = body.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        return stack_service.error(400, "'seed' must be an integer.", "invalid_request_error")

    ref_audio = body.get("ref_audio")
    voice = body.get("voice")
    ref_bytes = None
    if ref_audio is not None:
        if not isinstance(ref_audio, str):
            return stack_service.error(400, "'ref_audio' must be a base64 data: URL.", "invalid_request_error")
        ref_bytes, message = _decode_ref(ref_audio)
        if ref_bytes is None:
            return stack_service.error(400, message, "invalid_request_error")
    elif voice is not None:
        if not isinstance(voice, str) or model.resolve_voice_name(voice) is None:
            return stack_service.error(
                400, "unknown voice %r; see GET /voices." % (voice,), "invalid_request_error"
            )

    denoise = body.get("denoise", False)
    if not isinstance(denoise, bool):
        return stack_service.error(400, "'denoise' must be a boolean.", "invalid_request_error")

    def option(name: str, default, lo: float, hi: float, integer: bool = False):
        value = body.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("'%s' must be a number in [%s, %s]." % (name, lo, hi))
        if integer and not isinstance(value, int):
            raise ValueError("'%s' must be an integer." % name)
        if not np.isfinite(value) or value < lo or value > hi:
            raise ValueError("'%s' must be in [%s, %s]." % (name, lo, hi))
        return int(value) if integer else float(value)

    try:
        top_k = option("top_k", 25, 1, 1024, True)
        top_p = option("top_p", 0.95, 0.0, 1.0)
        repetition_penalty = option("repetition_penalty", 1.2, 1.0, 2.0)
        max_new_frames = option("max_new_frames", 300, 1, 4096, True)
        max_chars = option("max_chars", 256, 64, 512, True)
    except ValueError as error:
        return stack_service.error(400, str(error), "invalid_request_error")

    ref_path: Optional[str] = None
    try:
        if ref_bytes is not None:
            handle, ref_path = tempfile.mkstemp(suffix=".wav")
            with os.fdopen(handle, "wb") as file:
                file.write(ref_bytes)

        results = []
        with MODEL_LOCK:
            for take in range(takes):
                take_seed = (seed + take) if seed is not None else secrets.randbelow(2**31 - 1)
                take_temperature = temperatures[take % len(temperatures)]
                torch.manual_seed(take_seed)
                kwargs: Dict[str, Any] = {
                    "temperature": take_temperature,
                    "top_k": top_k,
                    "top_p": top_p,
                    "repetition_penalty": repetition_penalty,
                    "max_new_frames": max_new_frames,
                    "max_chars": max_chars,
                }
                if ref_path is not None:
                    kwargs["ref_audio"] = ref_path
                    kwargs["denoise"] = denoise
                elif voice is not None:
                    kwargs["voice"] = voice
                wavs = model.infer_batch(texts, **kwargs)
                encoded = []
                for index, wav in enumerate(wavs):
                    buffer = io.BytesIO()
                    sf.write(
                        buffer,
                        np.asarray(wav, dtype=np.float32),
                        SAMPLE_RATE,
                        format="WAV",
                        subtype="PCM_16",
                    )
                    encoded.append({"index": index, "wav": base64.b64encode(buffer.getvalue()).decode("ascii")})
                results.append(
                    {
                        "take": take,
                        "seed": take_seed,
                        "temperature": take_temperature,
                        "texts": encoded,
                    }
                )
        return {"model": MODEL_ID, "sample_rate": SAMPLE_RATE, "takes": results}
    except ValueError as error:
        return stack_service.error(400, str(error), "invalid_request_error")
    except Exception as error:  # noqa: BLE001 — report a failed generation as 500 with its message
        return stack_service.error(500, "synthesis failed: %s" % error, "server_error")
    finally:
        if ref_path is not None:
            try:
                os.unlink(ref_path)
            except OSError:
                pass
