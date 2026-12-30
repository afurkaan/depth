"""Local web app.   .venv/bin/python app/server.py   ->   http://localhost:8000

On a computer with one or two NVIDIA cards the models that need such a card run as well (app/workstation.sh).
Results for the example texts are stored in app/stored/, so every version can be shown everywhere.
"""
import argparse
import gzip
import hashlib
import json
import os
import threading

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import options
from runner import Runner

HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(HERE, "stored")
app = FastAPI(title="DEPTH")
runner = Runner()


def samples():
    with open(os.path.join(HERE, "samples.json"), encoding="utf-8") as f:
        return json.load(f)


def stored(sample):
    """{detector: [events]} computed earlier for an example text; {} if there are none or the text has changed since."""
    path = os.path.join(STORED, f"{sample['id']}.json.gz")
    if not os.path.exists(path):
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        saved = json.load(f)
    return saved["results"] if saved["sha256"] == hashlib.sha256(sample["text"].encode()).hexdigest() else {}


class Request(BaseModel):
    model: str
    text: str = Field(min_length=1, max_length=50_000)
    prompt: str = Field("", max_length=2_000)      # MAGRET: the question or key words behind the text
    live: bool = False                             # compute now, even where a stored result exists


@app.get("/api/models")
def models():
    return {"families": options.families(),
            "detectors": {i: {"state": runner.state[i], "slow": d.slow, "missing": d.missing() if runner.state[i] == "missing" else []}
                          for i, d in runner.detectors.items()}}


@app.get("/api/samples")
def get_samples():
    return [{**s, "stored": sorted(stored(s))} for s in samples()]


def events_for(req: Request):
    d = runner.detectors.get(req.model)
    if d is None:
        raise HTTPException(404, "no such model")
    ready = runner.state[d.id] in ("ready", "paused")
    if ready and (req.live or not d.slow):
        return runner.job(d.id, req.text, **({"prompt": req.prompt} if d.id.startswith("magret") else {}))
    old = next((stored(s).get(d.id) for s in samples() if s["text"] == req.text), None)
    if old is None:
        raise HTTPException(409, "model is not ready")
    return [{"type": "stored"}, *old]


@app.post("/api/analyze")
def analyze(req: Request):
    """Newline-delimited JSON, one line per event, sent as soon as the detector produces it."""
    return StreamingResponse((json.dumps(e) + "\n" for e in events_for(req)), media_type="application/x-ndjson")


app.mount("/", StaticFiles(directory=os.path.join(HERE, "web"), html=True))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--only", nargs="+", metavar="DETECTOR", help="load only these, e.g. gpt2 sgg-atd m-range")
    args = ap.parse_args()
    threading.Thread(target=runner.load_all, args=(args.only,), daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
