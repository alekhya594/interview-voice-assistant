import os
import json
import asyncio
import logging
import random
from typing import Any, Optional
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from azure.core.credentials import AzureKeyCredential
from azure.ai.voicelive.aio import connect
from azure.ai.voicelive.aio._patch import ConnectionError as VoiceLiveConnectionError

from assistant import BasicVoiceAssistant

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("main")

VOICE_LIVE_API_KEY = os.getenv("AZURE_VOICELIVE_API_KEY")
VOICE_LIVE_ENDPOINT = os.getenv("AZURE_VOICELIVE_ENDPOINT")
VOICE_LIVE_MODEL = os.getenv("VOICELIVE_MODEL", "gpt-4o-realtime-preview")

if not VOICE_LIVE_API_KEY or not VOICE_LIVE_ENDPOINT:
    raise ValueError("Missing AZURE_VOICELIVE_API_KEY or AZURE_VOICELIVE_ENDPOINT.")

# -----------------------------
# FastAPI app setup
# -----------------------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("data/recordings", exist_ok=True)
os.makedirs("data/transcripts", exist_ok=True)
app.mount("/files", StaticFiles(directory="data"), name="files")


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/api/transcripts")
async def get_transcripts():
    file_path = "data/transcripts/transcripts.json"
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return JSONResponse(content={"status": "success", "data": data})
        except Exception as e:
            logger.exception("Failed to read transcripts.json")
            return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)
    return JSONResponse(content={"status": "error", "message": "No transcripts found"}, status_code=404)


# -----------------------------
# Transcript persistence (aggregate file)
# -----------------------------
TRANSCRIPTS_DIR = Path("data/transcripts")
TRANSCRIPTS_JSON = TRANSCRIPTS_DIR / "transcripts.json"
TRANSCRIPTS_TXT = TRANSCRIPTS_DIR / "transcripts.txt"


def _ensure_transcript_dir():
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)


def _load_transcripts():
    _ensure_transcript_dir()
    if TRANSCRIPTS_JSON.exists():
        try:
            with open(TRANSCRIPTS_JSON, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def _append_transcript(role: str, text: str):
    if not text:
        return
    _ensure_transcript_dir()
    data = _load_transcripts()
    entry = {"role": role, "text": text}
    if data and data[-1].get("role") == role and data[-1].get("text") == text:
        return
    data.append(entry)
    try:
        with open(TRANSCRIPTS_JSON, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.warning(f"Failed writing transcripts.json: {e}")

    try:
        with open(TRANSCRIPTS_TXT, "a", encoding="utf-8") as f:
            f.write(f"{role}: {text}\n")
    except Exception as e:
        logger.warning(f"Failed appending transcripts.txt: {e}")

    logger.info(f"[TRANSCRIPT] {role}: {text}")


@app.websocket("/ws/audio")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connected")

    assistant: Optional[BasicVoiceAssistant] = None
    connection: Optional[Any] = None
    session_initialized = False
    forward_task: Optional[asyncio.Task] = None

    try:
        connection = await _open_connection_with_retry(
            endpoint=VOICE_LIVE_ENDPOINT,
            api_key=VOICE_LIVE_API_KEY,
            model=VOICE_LIVE_MODEL,
        )
        assistant = BasicVoiceAssistant(connection)
        await assistant.start_session()
        session_initialized = True

        async def forward_out_events():
            while True:
                evt = await assistant.out_events.get()
                etype = evt.get("type")

                if etype == "partial_transcript":
                    # Only forward user partials to avoid flicker
                    if evt.get("role") == "user":
                        await websocket.send_text(json.dumps(evt))

                elif etype == "transcript":
                    # Persist both user and bot final transcripts and send to UI
                    _append_transcript(evt.get("role", ""), evt.get("text", ""))
                    await websocket.send_text(json.dumps(evt))

                # Ignore other event types (if any) to keep behavior stable

        forward_task = asyncio.create_task(forward_out_events())

        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                logger.info("WebSocket disconnect received.")
                break

            if "bytes" in message:
                payload = message["bytes"]
                if isinstance(payload, memoryview):
                    payload = payload.tobytes()

                if payload == b"END_INTERVIEW":
                    logger.info("Interview end signal received.")
                    try:
                        await connection.input_audio_buffer.commit()
                    except Exception:
                        logger.exception("Commit during END_INTERVIEW failed")
                    break

                if not session_initialized:
                    logger.warning("Audio received before session initialized; dropping chunk.")
                    continue

                await assistant.process_audio_chunk(payload)
                response_audio = await assistant.get_response_audio()
                if response_audio:
                    await websocket.send_bytes(response_audio)

    except VoiceLiveConnectionError as e:
        logger.exception(f"Voice Live connection error: {e}")
    except Exception as e:
        logger.exception(f"WebSocket error: {e}")
    finally:
        if forward_task:
            forward_task.cancel()
            try:
                await forward_task
            except asyncio.CancelledError:
                pass

        if assistant:
            try:
                await assistant.cleanup()
            except Exception:
                logger.exception("Error during assistant cleanup")

        if connection:
            try:
                await connection.close()
            except Exception:
                logger.exception("Error closing Voice Live connection")

        try:
            await websocket.close()
        except RuntimeError:
            logger.warning("WebSocket already closed.")
        logger.info("WebSocket closed")


async def _open_connection_with_retry(
    endpoint: str,
    api_key: str,
    model: str,
    *,
    max_attempts: int = 3,
    base_delay: float = 0.6,
) -> Any:
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            ctx_mgr = connect(
                endpoint=endpoint,
                credential=AzureKeyCredential(api_key),
                model=model,
                connection_options={"timeout": 20, "heartbeat": 20, "max_msg_size": 10 * 1024 * 1024},
            )
            connection = await ctx_mgr.__aenter__()
            logger.info("Voice Live connection established.")
            return connection
        except Exception as e:
            last_exc = e
            logger.warning(f"Voice Live connect failed (attempt {attempt}/{max_attempts}): {e}")
            if attempt >= max_attempts:
                break
            backoff = min(5.0, base_delay * (2 ** (attempt - 1))) + random.uniform(0.0, 0.5)
            logger.info(f"Retrying in {backoff:.1f}s...")
            await asyncio.sleep(backoff)

    assert last_exc is not None
    raise last_exc