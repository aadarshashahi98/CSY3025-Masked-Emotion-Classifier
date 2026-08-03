"""FastAPI app exposing a /predict endpoint (optional)."""
from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn, tempfile, os
from .predict_controller import predict

app = FastAPI(title="Masked Emotion Classifier API")

@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[-1]) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        try:
            out = predict(tmp_path)
            return out
        finally:
            os.remove(tmp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
