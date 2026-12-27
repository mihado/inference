# The `vieneu` profile: VieNeu v3 Turbo (Vietnamese) on its own PyTorch runtime,
# not TEI and not behind the router — the router cannot route speech — so it has
# no tei.backend label and is reached on its own port. One GPU, no second replica.
FROM python:3.12-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
RUN pip install --no-cache-dir "vieneu[cuda]==3.9.2" fastapi==0.169.0 uvicorn==0.58.0
COPY vieneu/server.py ./server.py
COPY py-common/stack_service.py ./stack_service.py
EXPOSE 80
CMD ["python3", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "80", "--workers", "1"]
