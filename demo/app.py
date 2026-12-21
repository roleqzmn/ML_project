"""Voice-access demo: record or upload a voice clip and ask the trained CNN.

    python demo/app.py --model ~/Downloads/model.pt
"""
import argparse
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pipeline import AudioError, Model, RECORDING_THRESHOLD, analyze

STATIC = Path(__file__).resolve().parent / "static"
MAX_BYTES = 50 * 1024 * 1024

app = FastAPI(title="Voice access demo")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
model: Model | None = None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/model")
def model_info():
    return dict(name=model.name, options=model.options, threshold=model.threshold,
                epoch=model.epoch, file=model.path.name)


@app.post("/api/analyze")
def analyze_upload(file: UploadFile):
    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 50 MB. Choose a shorter recording.")
    try:
        return analyze(model, data, file.filename or "recording")
    except AudioError as error:
        raise HTTPException(422, str(error)) from error


def main():
    global model
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path.home() / "Downloads" / "model.pt",
                        help="Checkpoint saved by m1/training/train.py")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threshold", type=float,
                        help=f"Recording score cutoff (default: at least {RECORDING_THRESHOLD})")
    args = parser.parse_args()
    model = Model.load(args.model.expanduser(), args.threshold)
    print(f"Model: {model.name} {model.options}, threshold {model.threshold:.4f}")
    print(f"Open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
