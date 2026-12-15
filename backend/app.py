"""DermaAI API (v2).

    python backend/app.py        (from the repo root; then open http://localhost:5500)

One server for everything: the web page from frontend/ at "/", and the API next to it.
GET /api tells whether the model is loaded.

POST /predict with a photo (form field "file"). The answer keeps the v1 fields (disease,
confidence, alternatives, disclaimer), so the old frontend still works, and adds:
  status          "ok", "uncertain" (low confidence: show top3) or "retake" (bad or non-skin photo)
  reason, message why, in words a user understands
  top3            three best matches with probabilities (0-1)
  cancer_warning  true when skin cancer is likely enough that a doctor should look
  heatmap         the photo with the Grad-CAM heatmap, as a data URL for an <img> (null on retake)
  guard_score     photo guard error / its threshold: above 1 means "does not look like skin"
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import UnidentifiedImageError

from predictor import Predictor

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
PORT = 5500
MAX_UPLOAD = 10 * 1024 * 1024
DISCLAIMER = ("Educational tool, not a diagnosis. Always consult a dermatologist "
              "about any skin concern.")

predictor = None


@asynccontextmanager
async def lifespan(app):
    global predictor
    predictor = Predictor()
    print("DermaAI v2 model loaded", flush=True)
    yield


app = FastAPI(title="DermaAI API", description="Skin condition screening (educational)",
              version="2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api")
def status():
    return {"message": "DermaAI API is active", "version": "2.0",
            "classes": predictor.classes if predictor else []}


@app.post("/predict")
async def predict(file: UploadFile = File(...), heatmap: bool = True):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is loading, please try again shortly.")
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="Photo is larger than 10 MB.")
    try:
        result = await run_in_threadpool(predictor.predict, data, heatmap)
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Please upload a photo (JPG or PNG).")
    result["disclaimer"] = DISCLAIMER
    return result


# The web page. Mounted last, so /api and /predict above take priority.
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
else:
    app.get("/")(status)


if __name__ == "__main__":
    import uvicorn
    print(f"Open http://localhost:{PORT} once the model has loaded", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=PORT)
