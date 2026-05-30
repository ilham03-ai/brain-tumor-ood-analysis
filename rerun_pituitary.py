#!/Users/utente/micromamba/bin/python3
import json
import time
import random
from pathlib import Path
from inference_sdk import InferenceHTTPClient

API_KEY = os.environ["ROBOFLOW_API_KEY"]
WORKSPACE = "ilhams-workspace-egi8y"
WORKFLOW_ID = "general-segmentation-api"
DATASET_PATH = Path(os.environ.get("DATASET_PATH", "data/Testing")) / "pituitary"
RESULTS_FILE = Path(__file__).parent / "raw_results.json"

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY,
)


def run_inference(image_path: str, retries: int = 3) -> dict:
    for attempt in range(retries):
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
            if attempt < retries - 1:
                wait = 2 ** attempt + random.uniform(0, 1)
                print(f"    retry {attempt+1} in {wait:.1f}s ({e})")
                time.sleep(wait)
            else:
                return {"ok": False, "error": str(e)}


def main():
    data = json.loads(RESULTS_FILE.read_text())

    images = sorted(DATASET_PATH.glob("*.jpg"))
    sample = random.sample(images, min(50, len(images)))
    print(f"[pituitary] {len(sample)} images (with retry + 0.5s delay)")

    results = []
    for i, img_path in enumerate(sample):
        resp = run_inference(str(img_path))
        results.append({"image": img_path.name, "result": resp})
        print(f"  {i+1}/{len(sample)} {img_path.name} -> ok={resp['ok']}")
        time.sleep(0.5)

    data["pituitary"] = results
    RESULTS_FILE.write_text(json.dumps(data, indent=2))

    errors = sum(1 for e in results if not e["result"]["ok"])
    print(f"\npituitary: {len(results)} images, {errors} errors — updated {RESULTS_FILE}")


if __name__ == "__main__":
    main()
