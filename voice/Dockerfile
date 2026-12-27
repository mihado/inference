# The `voice` profile: VoxCPM2 on vLLM-Omni, its own Python runtime (not TEI
# and not behind the router — the router cannot route speech).
#
# vllm-omni's main requires vLLM 0.36.0 (its official image and the pinned
# wheel set), so the base image is that server. vllm-omni is installed from
# its repository at a pinned commit. voxcpm is the model's own Python package:
# vllm-omni's VoxCPM2 talker imports it for tokenization and prompt building,
# and it is not a vllm-omni runtime dependency, so it is installed here.
FROM vllm/vllm-openai:v0.36.0
ARG VLLM_OMNI_SHA=cd5f5354fe4cdda988f4a86d0c0673054aafd341
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/vllm-project/vllm-omni.git /opt/vllm-omni \
    && git -C /opt/vllm-omni checkout ${VLLM_OMNI_SHA}
RUN pip install --no-cache-dir /opt/vllm-omni voxcpm==2.0.3
COPY voice/voxcpm2-deploy.yaml /app/voxcpm2-deploy.yaml
EXPOSE 80
# The base image's ENTRYPOINT is "vllm serve"; clear it so vllm-omni's CLI runs.
ENTRYPOINT []
CMD ["sh", "-c", "exec vllm-omni serve \"${MODEL_VOICE:-openbmb/VoxCPM2}\" --omni --host 0.0.0.0 --port 80 --deploy-config /app/voxcpm2-deploy.yaml --trust-remote-code"]
