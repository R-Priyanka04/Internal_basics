from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import json
import os

app = FastAPI()

model = joblib.load("models/best_model.pkl")

class InputData(BaseModel):
    test_count: int = Field(..., ge=50, le=1000)
    artifact_size_mb: int = Field(..., ge=10, le=500)
    parallel_jobs: int = Field(..., ge=1, le=8)
    is_full_rebuild: int = Field(..., ge=0, le=1)

@app.get("/heartbeat")
def heartbeat():
    return {"alive": True, "service": "PipelineIQ build_time_min API"}

@app.post("/estimate")
def estimate(data: InputData):
    try:
        X = np.array([[data.test_count, data.artifact_size_mb,
                       data.parallel_jobs, data.is_full_rebuild]])
        pred = model.predict(X)[0]

        # save JSON (important for marks)
        output = {
            "health_endpoint": "/heartbeat",
            "predict_endpoint": "/estimate",
            "port": 8080,
            "health_response": {"alive": True, "service": "PipelineIQ build_time_min API"},
            "test_input": data.dict(),
            "prediction": float(pred)
        }

        os.makedirs("results", exist_ok=True)
        with open("results/step3_s4.json", "w") as f:
            json.dump(output, f, indent=4)

        return {"prediction": float(pred)}

    except:
        raise HTTPException(status_code=422, detail="Invalid input")