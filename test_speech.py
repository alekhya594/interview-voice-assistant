import asyncio
import websockets
import json
import struct
import wave
import sys
from pathlib import Path

WS_URL = "ws://127.0.0.1:8001/ws/audio"  # <-- change if needed

SESSION_UPDATE = {
    "type": "session.update",
    "session": {
        "instructions": "You are interviewer. Please take technical interview...",
        "modalities": ["audio", "text"],
        "turn_detection": {"type": "server_vad"}
    }
}

def wav_to_pcm_bytes(wav_path: Path) -> bytes:
    with wave.open(str(wav_path), "rb") as w:
        channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        framerate = w.getframerate()
        if channels != 1 or sampwidth != 2:
            raise ValueError(f"Require mono 16-bit WAV. Got channels={channels}, sampwidth={sampwidth}")
        frames = w.readframes(w.getnframes())
    return frames  # raw PCM16LE

async def run(audio_path: str):
    path = Path(audio_path)
    if not path.exists():
        print(f"File not found: {path}")
        return

    # If WAV, extract PCM; if PCM, read as-is
    if path.suffix.lower() == ".wav":
        pcm_bytes = wav_to_pcm_bytes(path)
    else:
        pcm_bytes = path.read_bytes()

    async with websockets.connect(WS_URL, max_size=10 * 1024 * 1024) as ws:
        # 1) send session.update first
        await ws.send(json.dumps(SESSION_UPDATE))
        print("Sent session.update")

        # 2) start receiver task to print live transcripts
        async def recv_task():
            try:
                async for msg in ws:
                    if isinstance(msg, (bytes, bytearray)):
                        # server may push TTS audio; we ignore in this test client
                        continue
                    try:
                        data = json.loads(msg)
                    except Exception:
                        continue
                    if data.get("type") == "transcript":
                        print(f"[{data.get('role')}] {data.get('text')}")
            except Exception as e:
                print("Receiver ended:", e)

        consumer = asyncio.create_task(recv_task())

        # 3) stream PCM bytes in chunks (~100ms at 16kHz mono = 3200 bytes)
        chunk_size = 3200
        for i in range(0, len(pcm_bytes), chunk_size):
            await ws.send(pcm_bytes[i : i + chunk_size])
            await asyncio.sleep(0.1)

        # 4) tell server we’re done
        await ws.send(b"END_INTERVIEW")

        # small grace period to receive final messages
        await asyncio.sleep(0.5)
        consumer.cancel()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python client_python.py <path-to-audio.wav|pcm>")
        sys.exit(1)
    asyncio.run(run(sys.argv[1]))