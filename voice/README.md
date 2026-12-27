# Voice

- VoxCPM2 speech synthesis on vLLM-Omni, its own Python runtime. No `tei.backend` label: the router cannot route speech, so the service is reached on its own port.
- `voice` profile, one GPU, port 8086 (`127.0.0.1:${PORT_VOICE:-8086}`), one replica. `make up-voice` / `make down-voice`.
- Image: `vllm/vllm-openai:v0.36.0` plus vllm-omni at a pinned commit and voxcpm 2.0.3 (the VoxCPM2 talker imports voxcpm itself). The deploy config `voxcpm2-deploy.yaml` pins the generation settings (`cfg_value` 2.0, `inference_timesteps` 20) and a 16 GB-sized memory budget: `gpu_memory_utilization` 0.75, `kv_cache_memory_bytes` 4 GiB, `max_num_seqs` 8, `max_model_len` 4096. Measured peak is about 11 GiB of the card, so it fits beside the default services on a 16 GB A4000.
- The model is `MODEL_VOICE` (default `openbmb/VoxCPM2`), cached in the shared HF cache like the other services. `VOICE_HF_CACHE` overrides the cache mount for this service only (defaults to `HF_CACHE`), so a voice-only cache leaves the rest of the stack untouched. Precomputed voice profiles are read from `VOICE_DIR` (default `$HOME/.vllm-omni/voices`, mounted at `/voices`): drop a `custom_voice_manifest.json` plus `<name>.safetensors` made by vllm-omni's `precompute_custom_voice.py` there and pass `voice="<name>"`.

## API

OpenAI-compatible `POST /v1/audio/speech`; `GET /health` is the healthcheck.

```sh
curl -s http://127.0.0.1:8086/v1/audio/speech \
  -H 'content-type: application/json' \
  -d '{"model":"openbmb/VoxCPM2","voice":"default","input":"Hello.","seed":5}' \
  --output out.wav
```

- `ref_audio` (base64 data URL or http/https) alone clones a voice (reference mode). `ref_audio` + `ref_text` adds the exact transcript (continuation mode). The two are exclusive per request: when `ref_text` is present the request uses prompt/continuation audio only; to reproduce the Python script's `reference_wav_path` + `prompt_wav_path` + `prompt_text` combined mode, precompute a custom voice (`precompute_custom_voice.py --mode ref_continuation`) and pass `voice="<name>"`.
- A leading `(voice description)` in `input` is passed to the model and is not spoken.
- `seed` is per-request. Same request and seed is byte-identical when it runs alone. Inside a concurrent batch the output is not reproducible (batch composition changes the audio); `"seeded_isolation": true` makes a seeded request run alone and match the standalone output, at the cost of batching.
- `cfg_value` and `inference_timesteps` are startup settings in `voxcpm2-deploy.yaml`, not request fields; restart to change. `VLLM_OMNI_SPEECH_CFG_VALUE` overrides `cfg_value`.
- No router support: clients use the port directly. `voice` is not a `tei.backend` service and does not appear in `make models`.
