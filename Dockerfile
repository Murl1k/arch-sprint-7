FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY scripts scripts
COPY knowledge_base knowledge_base
COPY malicious malicious
COPY faiss_index faiss_index

ENTRYPOINT ["python", "scripts/bot.py"]
