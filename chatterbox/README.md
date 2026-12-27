# Chatterbox

- Chatterbox Original (English) on vLLM-Omni, its own Python runtime. No `tei.backend` label: the router cannot route speech, so clients call `POST /v1/audio/speech` directly on `127.0.0.1:${PORT_CHATTERBOX:-8087}`.
- `chatterbox` profile, one GPU, one replica. `make up-chatterbox` / `make down-chatterbox`; `GPU=1` picks the card. Starting it builds/starts only this service, never the router or the default stack.
- `POST /v1/audio/speech` is the stock vLLM-Omni Chatterbox surface: `input` (text), `ref_audio` (base64 `data:audio/wav;base64,...` to clone; omit for the built-in voice), `extra_params.exaggeration` and `extra_params.cfg_weight` (per request; defaults 0.5 / 0.3 from `chatterbox-deploy.yaml`), `seed` (per request), `response_format`, `max_new_tokens`. `voice` is a required placeholder (`"default"`). Other sampling defaults are upstream's: temperature 0.8, top_p 1.0, min_p 0.05, repetition_penalty 1.2.
- `chatterbox-deploy.yaml` resizes vLLM-Omni's H100 profile for a 16 GB A4000: stage 0 `gpu_memory_utilization` 0.40 / `max_num_seqs` 16 (8 guided requests), stage 1 0.25 / 8, `max_model_len` 2048, connector `generation_min_batch_size` 8. Measured: ~224 s to `/health` on first start (vLLM compile/graph warmup); idle 9,708 MiB total on the card including the 1,513 MiB default stack; peak 10,446 MiB while serving 8 concurrent requests. It fits beside the default services.
- The first start downloads the whole `ResembleAI/chatterbox` repository (~13 GB, including the 23-language weights) into the cache mount (`CHATTERBOX_HF_CACHE`, defaulting to `HF_CACHE`). CPU threads are capped by `SPEECH_CPU_THREADS` (default 2).

```python
import base64, json, urllib.request
ref = "data:audio/wav;base64," + base64.b64encode(open("harper-sample.wav", "rb").read()).decode()
body = {
    "model": "ResembleAI/chatterbox",
    "voice": "default",
    "input": "I lifted the lamp. It only reached halfway.",
    "ref_audio": ref,
    "extra_params": {"exaggeration": 0.5, "cfg_weight": 0.3},
    "seed": 6,
    "response_format": "wav",
}
req = urllib.request.Request("http://127.0.0.1:8087/v1/audio/speech",
                             data=json.dumps(body).encode(),
                             headers={"content-type": "application/json"})
open("out.wav", "wb").write(urllib.request.urlopen(req, timeout=300).read())
```
