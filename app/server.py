"""Local web app.   .venv/bin/python app/server.py   ->   http://localhost:8000"""
import argparse
import json
import os
import threading
import traceback

import uvicorn
from fastapi import FastAPI, HTTPException, Request as Upload
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import documents
from detectors import DETECTORS

HERE = os.path.dirname(os.path.abspath(__file__))
app = FastAPI(title="DEPTH")
by_id = {d.id: d for d in DETECTORS}
state = {d.id: "loading" for d in DETECTORS}


def load_all():
    for d in DETECTORS:
        if d.missing():
            state[d.id] = "missing"
            print(f"{d.name}: not available, missing {', '.join(d.missing())}", flush=True)
            continue
        try:
            d.load()
            state[d.id] = "ready"
            print(f"{d.name}: ready", flush=True)
        except Exception:
            state[d.id] = "error"
            traceback.print_exc()


class Request(BaseModel):
    model: str
    text: str = Field(min_length=1, max_length=documents.MAX_CHARS)


@app.get("/api/models")
def models():
    return [{"id": d.id, "name": d.name, "paper": d.paper, "state": state[d.id],
             "missing": d.missing() if state[d.id] == "missing" else [],
             "metrics": d.metrics() if state[d.id] == "ready" else None} for d in DETECTORS]


@app.get("/api/samples")
def samples():
    with open(os.path.join(HERE, "samples.json"), encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/file")
async def file(name: str, upload: Upload):
    """The text of a PDF, Word or text file, sent as the body of the request."""
    data = bytearray()
    async for chunk in upload.stream():
        data += chunk
        if len(data) > documents.MAX_BYTES:
            raise HTTPException(400, "size")
    try:
        return {"text": await run_in_threadpool(documents.read, name, bytes(data))}
    except documents.Unreadable as e:
        raise HTTPException(400, str(e))


@app.post("/api/analyze")
def analyze(req: Request):
    """Newline-delimited JSON, one line per event, sent as soon as the detector produces it."""
    if state.get(req.model) != "ready":
        raise HTTPException(409, "model is not ready")

    def lines():
        try:
            for event in by_id[req.model].run(req.text):
                yield json.dumps(event) + "\n"
        except Exception:
            traceback.print_exc()
            yield json.dumps({"type": "error"}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


app.mount("/", StaticFiles(directory=os.path.join(HERE, "web"), html=True))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    threading.Thread(target=load_all, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
