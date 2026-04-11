import asyncio
import io
import os
import re
import wave

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel, VoiceClonePromptItem

# ---------------------------------------------------------------------------
# Config from env
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.environ.get("TTS_MODEL_PATH", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
DEVICE = os.environ.get("TTS_DEVICE", "cuda:0")
DTYPE_STR = os.environ.get("TTS_DTYPE", "bfloat16")
REF_AUDIO = os.environ.get("TTS_REF_AUDIO", os.path.join(_HERE, "reference_voice.m4a"))
REF_TEXT_FILE = os.environ.get("TTS_REF_TEXT_FILE", os.path.join(_HERE, "reference_text.txt"))
ATTN_IMPL = os.environ.get("TTS_ATTN_IMPL", "sdpa")

def _load_ref_text() -> str:
    if os.path.isfile(REF_TEXT_FILE):
        return open(REF_TEXT_FILE, encoding="utf-8").read().strip()
    return ""

REF_TEXT = _load_ref_text()

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

# ---------------------------------------------------------------------------
# App + startup
# ---------------------------------------------------------------------------
app = FastAPI(title="Qwen3-TTS Server")

_model: Qwen3TTSModel = None
_voice_prompt: VoiceClonePromptItem = None
_sample_rate: int = None
_ready: bool = False
_inference_lock: asyncio.Lock = None


@app.get("/health")
def health():
    return {"status": "ready" if _ready else "loading"}


@app.on_event("startup")
async def load_model():
    global _model, _voice_prompt, _sample_rate, _inference_lock, _ready

    _inference_lock = asyncio.Lock()

    dtype = DTYPE_MAP.get(DTYPE_STR, torch.bfloat16)

    _model = Qwen3TTSModel.from_pretrained(
        MODEL_PATH,
        device_map=DEVICE,
        torch_dtype=dtype,
        attn_implementation=ATTN_IMPL,
    )

    # Pre-encode reference voice once
    x_vector_only = REF_TEXT == ""
    prompts = _model.create_voice_clone_prompt(
        ref_audio=REF_AUDIO,
        ref_text=REF_TEXT if not x_vector_only else None,
        x_vector_only_mode=x_vector_only,
    )
    _voice_prompt = prompts  # list[VoiceClonePromptItem]

    # Probe sample rate with a silent dummy (cheapest way without generating audio)
    # The model exposes it via the codec config
    try:
        _sample_rate = _model.model.speech_tokenizer.sample_rate
    except Exception:
        _sample_rate = 24000  # fallback

    _ready = True


# ---------------------------------------------------------------------------
# Request schema
# ---------------------------------------------------------------------------
class SynthesizeRequest(BaseModel):
    text: str
    language: str = "Auto"
    temperature: float = Field(default=0.9, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=1)
    max_new_tokens: int = Field(default=2048, ge=1, le=8192)
    repetition_penalty: float = Field(default=1.05, ge=1.0)
    subtalker_temperature: float = 0.9
    subtalker_top_p: float = 1.0
    subtalker_top_k: int = 50


# ---------------------------------------------------------------------------
# WAV helper
# ---------------------------------------------------------------------------
def _to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Text chunking helper
# ---------------------------------------------------------------------------
_SENTENCE_RE = re.compile(r'(?<=[.!?])\s+')

def _split_sentences(text: str, max_chars: int = 200) -> list[str]:
    """Split text into sentence-level chunks, merging short ones."""
    raw = _SENTENCE_RE.split(text.strip())
    chunks: list[str] = []
    current = ""
    for sentence in raw:
        sentence = sentence.strip()
        if not sentence:
            continue
        if current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = (current + " " + sentence).strip() if current else sentence
    if current:
        chunks.append(current)
    return chunks or [text.strip()]


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@app.post("/synthesize")
async def synthesize(req: SynthesizeRequest):
    if not _ready:
        raise HTTPException(status_code=503, detail="Model not ready")
    async with _inference_lock:
        wavs, sr = _model.generate_voice_clone(
            text=req.text,
            language=req.language,
            voice_clone_prompt=_voice_prompt,
            non_streaming_mode=False,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            max_new_tokens=req.max_new_tokens,
            repetition_penalty=req.repetition_penalty,
            subtalker_temperature=req.subtalker_temperature,
            subtalker_top_p=req.subtalker_top_p,
            subtalker_top_k=req.subtalker_top_k,
            do_sample=True,
        )

        audio = wavs[0]
        wav_bytes = _to_wav_bytes(audio, sr)
        duration = len(audio) / sr

    chunk_size = 65536

    def iter_chunks():
        for i in range(0, len(wav_bytes), chunk_size):
            yield wav_bytes[i : i + chunk_size]

    return StreamingResponse(
        iter_chunks(),
        media_type="audio/wav",
        headers={
            "X-Sample-Rate": str(sr),
            "X-Audio-Duration-Seconds": f"{duration:.3f}",
            "Content-Length": str(len(wav_bytes)),
        },
    )


@app.post("/synthesize_full")
async def synthesize_full(req: SynthesizeRequest):
    """Accept full text, chunk server-side, stream each chunk's raw PCM back
    as it finishes so the client can start playing immediately."""
    if not _ready:
        raise HTTPException(status_code=503, detail="Model not ready")

    chunks = _split_sentences(req.text)

    async def generate():
        async with _inference_lock:
            for chunk in chunks:
                wavs, sr = _model.generate_voice_clone(
                    text=chunk,
                    language=req.language,
                    voice_clone_prompt=_voice_prompt,
                    non_streaming_mode=False,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                    max_new_tokens=req.max_new_tokens,
                    repetition_penalty=req.repetition_penalty,
                    subtalker_temperature=req.subtalker_temperature,
                    subtalker_top_p=req.subtalker_top_p,
                    subtalker_top_k=req.subtalker_top_k,
                    do_sample=True,
                )
                audio = wavs[0]
                pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
                yield pcm

    return StreamingResponse(
        generate(),
        media_type="audio/pcm",
        headers={"X-Sample-Rate": str(_sample_rate)},
    )
