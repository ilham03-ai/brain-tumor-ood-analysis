#!/Users/utente/micromamba/bin/python3
import os
import json
import time
import random
from pathlib import Path
from inference_sdk import InferenceHTTPClient

API_KEY = "PRZAcqc5bEkVqQqW2iyK"
WORKSPACE = "ilhams-workspace-egi8y"
WORKFLOW_ID = "general-segmentation-api"
DATASET_PATH = Path("/Users/utente/Downloads/archive/Testing")
TUMOR_CLASSES = ["glioma", "meningioma", "pituitary"]
RESULTS_FILE = Path("/Users/utente/brain_tumor_eval/raw_results.json")
SAMPLE_PER_CLASS = 50

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY,
)


def run_inference(image_path: str) -> dict:
    try:
        result = client.run_workflow(
            workspace_name=WORKSPACE,
            workflow_id=WORKFLOW_ID,
            images={"image": image_path},
            parameters={"classes": "tumor"},
            use_cache=True,
        )
        return {"ok": True, "data": result}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def collect(seed: int = 42) -> dict:
    random.seed(seed)
    results = {}
    for cls in TUMOR_CLASSES:
        cls_path = DATASET_PATH / cls
        images = sorted(cls_path.glob("*.jpg"))
        sample = random.sample(images, min(SAMPLE_PER_CLASS, len(images)))
        results[cls] = []
        print(f"[{cls}] {len(sample)} images")
        for i, img_path in enumerate(sample):
            resp = run_inference(str(img_path))
            results[cls].append({"image": img_path.name, "result": resp})
            print(f"  {i+1}/{len(sample)} {img_path.name} -> ok={resp['ok']}")
            time.sleep(0.15)
    return results


def main():
    if RESULTS_FILE.exists():
        print(f"results already exist at {RESULTS_FILE}, skipping inference")
        print("delete the file to re-run")
        return

    print("starting inference...")
    results = collect()
    RESULTS_FILE.write_text(json.dumps(results, indent=2))
    print(f"\nsaved to {RESULTS_FILE}")

    # quick summary
    for cls, entries in results.items():
        errors = sum(1 for e in entries if not e["result"]["ok"])
        print(f"{cls}: {len(entries)} images, {errors} errors")


if __name__ == "__main__":
    main()
