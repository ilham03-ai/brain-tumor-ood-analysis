# Brain Tumor OOD Failure Analysis

Systematic evaluation of a general-purpose segmentation model (Roboflow `general-segmentation-api`) on brain MRI images. The model was not trained on medical data — this project documents *how* and *why* it fails across three tumor types.

## Setup

```bash
pip install inference-sdk matplotlib numpy pillow
```

Set your Roboflow API key before running:

```bash
export ROBOFLOW_API_KEY=your_key_here
export DATASET_PATH=/path/to/archive/Testing   # folder with glioma/ meningioma/ pituitary/ subdirs
```

## Dataset

[Brain Tumor MRI Dataset](https://universe.roboflow.com/brain-tumor-jolxi/brain-tumor-detection-o0ggc) — 4 classes, 400 test images each.

This project uses only the 3 tumor classes (glioma, meningioma, pituitary), 50 random samples each.

```
Testing/
├── glioma/        400 images
├── meningioma/    400 images
└── pituitary/     400 images
```

## Usage

```bash
# Step 1 — run inference (saves raw_results.json, skips if file exists)
python3 eval.py

# Step 2 — generate plots
python3 analyze.py
```

Plots are saved to `plots/`.

## Results

| Class | Processed | Detected | Detection Rate | FN Rate | Mean Confidence |
|-------|-----------|----------|---------------|---------|-----------------|
| glioma | 50 | 13 | **26%** | 74% | 0.626 |
| meningioma | 39 | 1 | **3%** | 97% | 0.658 |
| pituitary | 50 | 0 | **0%** | 100% | — |

![Overview dashboard](plots/overview.png)

![Failure breakdown](plots/failure_breakdown.png)

![Glioma detections](plots/glioma_detections.png)

## Analysis

The numbers break down roughly as expected once you look at what each tumor type actually looks like on an MRI.

Gliomas are the bulky ones — large, irregular masses that eat into surrounding tissue and show up with decent contrast. They're the closest thing in this dataset to a "normal" segmentation target, which probably explains why the model occasionally picks them up. Even then, 26% is not good, and the mask sizes were all over the place (357–12,648 px²), which tracks with how variable glioma morphology is.

Meningiomas were basically invisible to the model. They sit at the edge of the brain, rounded, well-defined — but that definition works against them here because they blend into the skull margin rather than popping out as a distinct region. One detection out of 39 images. Not much to say about that.

Pituitary tumors: zero detections. They're small, tucked into a specific spot at the base of the brain, and the signal difference from normal tissue is subtle. A model that has never seen medical imaging doesn't know where to look, and there's not enough visual contrast to trigger anything even by accident.

The general pattern is that failure isn't uniform — it scales with how little the tumor resembles anything in a natural-image training set. That's not a surprising finding, but it's useful to see it laid out concretely across three different classes rather than just asserting it.

## License

Dataset: [Public Domain CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)

## Citation

If you use the dataset, please cite:

```bibtex
@misc{ brain-tumor-detection-o0ggc_dataset,
  title = { brain tumor detection Dataset },
  type = { Open Source Dataset },
  author = { brain tumor },
  howpublished = { \url{ https://universe.roboflow.com/brain-tumor-jolxi/brain-tumor-detection-o0ggc } },
  url = { https://universe.roboflow.com/brain-tumor-jolxi/brain-tumor-detection-o0ggc },
  journal = { Roboflow Universe },
  publisher = { Roboflow },
  year = { 2024 },
  month = { jul },
  note = { visited on 2026-05-29 },
}
```

## Project structure

```
brain_tumor_eval/
├── eval.py              # inference script (saves raw_results.json)
├── rerun_pituitary.py   # retry script with backoff (used to recover from rate limiting)
├── analyze.py           # analysis + plot generation
├── raw_results.json     # raw API responses (not committed)
└── plots/
    ├── overview.png
    ├── failure_breakdown.png
    └── glioma_detections.png
```
