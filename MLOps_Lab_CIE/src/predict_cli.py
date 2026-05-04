import argparse
import joblib
import numpy as np
import json
import os

parser = argparse.ArgumentParser()

parser.add_argument("--test_count", type=int)
parser.add_argument("--artifact_size_mb", type=int)
parser.add_argument("--parallel_jobs", type=int)
parser.add_argument("--is_full_rebuild", type=int)

args = parser.parse_args()

model = joblib.load("models/best_model.pkl")

X = np.array([[args.test_count, args.artifact_size_mb,
               args.parallel_jobs, args.is_full_rebuild]])

pred = model.predict(X)[0]

output = {
    "image_name": "pipelineiq-predictor",
    "image_tag": "v1",
    "base_image": "python:3.12-slim",
    "test_input": vars(args),
    "prediction": float(pred)
}

os.makedirs("results", exist_ok=True)

with open("results/step2_s3.json", "w") as f:
    json.dump(output, f, indent=4)

print(pred)