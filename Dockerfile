FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    MODEL_ID=facebook/mms-tts-tgl

WORKDIR /app

# Install CPU-only PyTorch first to avoid downloading massive CUDA packages
RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
    transformers scipy numpy fastapi "uvicorn[standard]"

# Pre-download model weights into the image layer
RUN python -c "from transformers import AutoTokenizer, VitsModel; \
    AutoTokenizer.from_pretrained('${MODEL_ID}'); \
    VitsModel.from_pretrained('${MODEL_ID}')"

COPY app.py .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
