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
| meningioma | 39 ¹ | 1 | **3%** | 97% | 0.658 |
| pituitary | 50 | 0 | **0%** | 100% | — |

¹ 11 images failed due to API rate limiting during the first run and were excluded.

![Overview dashboard](plots/overview.png)

![Failure breakdown](plots/failure_breakdown.png)

![Glioma detections](plots/glioma_detections.png)

## Analysis

The failure is uneven rather than uniformly bad. Glioma is the only class with any real signal: 13 detections out of 50 images. That matches the visual pattern in the sample outputs. Gliomas are often larger and higher-contrast than the other two classes, so the model at least has a chance to lock onto a visible region. Even there, performance is weak, and the detected mask sizes vary a lot (357–12,648 px²), which suggests the model is not responding consistently to the same kind of structure.

Meningioma mostly collapses to misses: 1 detection out of 39 processed images. In these scans the tumor is usually more localized and often sits near the outer boundary of the brain, where the model appears to confuse tumor structure with surrounding anatomy.

Pituitary is the clearest failure case: 0 detections out of 50. These tumors are small and anatomically specific, so a general-purpose segmentation model has very little to work with unless it already carries some domain-specific prior.

The useful takeaway is not just that recall is low, but that it degrades by class in a way that tracks visual salience. The more the target looks like a large, separable region, the more often the model fires. Once that cue gets weaker, recall drops to nearly zero.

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
├── rerun_pituitary.py   # one-off retry script with backoff — use if a class batch fails with network errors
├── analyze.py           # analysis + plot generation
├── raw_results.json     # raw API responses (not committed)
└── plots/
    ├── overview.png
    ├── failure_breakdown.png
    └── glioma_detections.png
```
