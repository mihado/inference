# The `chatterbox` profile: Chatterbox Original (English) on vLLM-Omni, its
# own Python runtime. Not TEI and not behind the router — the router cannot
# route speech — so it has no tei.backend label and binds its own port. One
# GPU, no second replica. Deploy config: chatterbox/compose.chatterbox.yml.
FROM vllm/vllm-openai:v0.36.0
ARG VLLM_OMNI_SHA=cd5f5354fe4cdda988f4a86d0c0673054aafd341
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/vllm-project/vllm-omni.git /opt/vllm-omni \
    && git -C /opt/vllm-omni checkout ${VLLM_OMNI_SHA}
RUN pip install --no-cache-dir /opt/vllm-omni pyloudnorm==0.1.1
COPY chatterbox/chatterbox-deploy.yaml /app/chatterbox-deploy.yaml
EXPOSE 80
ENTRYPOINT []
CMD ["sh", "-c", "exec vllm-omni serve \"${MODEL_CHATTERBOX:-ResembleAI/chatterbox}\" --omni --host 0.0.0.0 --port 80 --deploy-config /app/chatterbox-deploy.yaml --trust-remote-code"]
