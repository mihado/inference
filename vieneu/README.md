# VieNeu

- VieNeu v3 Turbo (Vietnamese) on its own PyTorch runtime (not TEI, not vLLM-Omni). No `tei.backend` label: the router cannot route speech, so clients call the service directly on `127.0.0.1:${PORT_VIENEU:-8088}`.
- `vieneu` profile, one GPU, one replica. `make up-vieneu` / `make down-vieneu`; `GPU=1` picks the card. Starting it builds/starts only this service, never the router or the default stack.
- The upstream OpenAI-compatible server (`apps/openai_speech.py` in pnnbao97/VieNeu-TTS) is streaming single-text only, enrolls reference voices through an upload endpoint, and has no seed, per-request reference audio/denoise, or multi-text/multi-take request. This service is a thin FastAPI wrapper over `Vieneu.infer_batch` with those controls.

## API

`POST /speak`, JSON:

- `texts` — array of 1–64 strings (required). `takes` — 1–16, default 1.
- `seed` — optional int; take `k` uses `seed + k`, and each take's seed is returned. Omit for random seeds.
- `temperature` — number or array in `[0, 2]`, default 0.8; an array cycles per take (e.g. `[0.6, 0.7, 0.8, 0.9]`).
- `ref_audio` — base64 `data:audio/...;base64,...` to clone a voice (wins over `voice`); `denoise` — bool, default false. `voice` — preset name/alias (no reference audio); `GET /voices` lists the 25 presets and the default (`Hải Đăng`). Pass the reference clip per request; nothing is baked into the image.
- Optional: `top_k` 25, `top_p` 0.95, `repetition_penalty` 1.2, `max_new_frames` 300, `max_chars` 256.

Response: `{"model":"vieneu-v3-turbo","sample_rate":48000,"takes":[{"take":0,"seed":1,"temperature":0.8,"texts":[{"index":0,"wav":"<base64 PCM_16 WAV>"}]}]}`. One take is one `infer_batch(texts)` call; a 7-text × 8-take call returns 50 MB of JSON.

```python
import base64, json, urllib.request
ref = "data:audio/wav;base64," + base64.b64encode(open("harper-sample-7s.wav", "rb").read()).decode()
body = {
    "texts": ["Tôi giơ đèn lên. Ánh đèn chỉ với được nửa nhà."],
    "takes": 2,
    "temperature": [0.6, 0.7],
    "seed": 1,
    "ref_audio": ref,
    "denoise": False,
}
req = urllib.request.Request("http://127.0.0.1:8088/speak",
                             data=json.dumps(body).encode(),
                             headers={"content-type": "application/json"})
out = json.load(urllib.request.urlopen(req, timeout=300))
for take in out["takes"]:
    for item in take["texts"]:
        open(f"out-{take['take']}-{item['index']}.wav", "wb").write(base64.b64decode(item["wav"]))
```

Measured on an RTX A4000: ~15 s to `/info` (load ~11 s + warmup ~4 s); idle 2,400 MiB total on the card including the 1,513 MiB default stack; a 56-take call (7 texts × 8 takes, 393 s of voice) took 24.5 s and peaked at 3,680 MiB total (~2.2 GiB above the stack). Runs in float32 with `VIENEU_GPU_MEMORY_FRACTION` 0.35 (cap); CPU threads are capped by `SPEECH_CPU_THREADS` (default 2). First start downloads the model into the cache mount (`VIENEU_HF_CACHE`, defaulting to `HF_CACHE`).
