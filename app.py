import io
import os
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import scipy.io.wavfile
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, VitsModel, set_seed

MODEL_ID = os.getenv("MODEL_ID", "facebook/mms-tts-tgl")
ROOT_PATH = os.getenv("ROOT_PATH", "")
NUM_THREADS = int(os.getenv("TORCH_NUM_THREADS", "4"))

torch.set_num_threads(NUM_THREADS)

ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = VitsModel.from_pretrained(MODEL_ID)
    model.eval()
    ml_models["tokenizer"] = tokenizer
    ml_models["model"] = model
    yield
    ml_models.clear()


app = FastAPI(
    title="MMS-TTS Tagalog API",
    version="1.0.0",
    root_path=ROOT_PATH,
    lifespan=lifespan,
)


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    seed: Optional[int] = Field(default=42)


class OpenAISpeechRequest(BaseModel):
    model: str = "mms-tts-tgl"
    input: str = Field(..., min_length=1, max_length=2000)
    voice: str = "tgl-default"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    seed: Optional[int] = Field(default=42)


def synthesize_wav(text: str, speed: float = 1.0, seed: Optional[int] = 42) -> bytes:
    tokenizer = ml_models["tokenizer"]
    model = ml_models["model"]

    if seed is not None:
        set_seed(seed)

    model.speaking_rate = speed
    inputs = tokenizer(text.strip(), return_tensors="pt")

    if inputs["input_ids"].shape[1] == 0:
        raise HTTPException(status_code=400, detail="Input produced no valid tokens.")

    with torch.no_grad():
        waveform = model(**inputs).waveform.squeeze().cpu().numpy()

    # Convert float32 [-1.0, 1.0] to standard 16-bit PCM WAV
    waveform_int16 = np.clip(waveform * 32767, -32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    scipy.io.wavfile.write(buf, rate=model.config.sampling_rate, data=waveform_int16)
    return buf.getvalue()


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID}


@app.post("/tts")
def tts(req: TTSRequest):
    wav_bytes = synthesize_wav(req.text, speed=req.speed, seed=req.seed)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.post("/v1/audio/speech")
def openai_speech(req: OpenAISpeechRequest):
    wav_bytes = synthesize_wav(req.input, speed=req.speed, seed=req.seed)
    return Response(content=wav_bytes, media_type="audio/wav")
