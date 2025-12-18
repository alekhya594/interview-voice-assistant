# mini_ws.py
from fastapi import FastAPI, WebSocket
import uvicorn

app = FastAPI()

@app.websocket("/ws-echo")
async def ws_echo(ws: WebSocket):
    await ws.accept()
    await ws.send_text('{"type":"status","message":"echo_connected"}')
    try:
        while True:
            msg = await ws.receive_text()
            await ws.send_text(f"echo:{msg}")
    except Exception:
        await ws.close()

if __name__ == "__main__":
    # No reload, no CORS, simple localhost bind for testing
    uvicorn.run("mini_ws:app", host="127.0.0.1", port=8010, reload=False)