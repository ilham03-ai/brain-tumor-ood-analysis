# Brain Tumor OOD Failure Analysis

Systematic evaluation of a general-purpose segmentation model (Roboflow `general-segmentation-api`) on brain MRI images. The model was not trained on medical data — this project documents *how* and *why* it fails across three tumor types.

## Setup

```bash
pip install inference-sdk matplotlib numpy pillow
```

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) — 4 classes, 400 test images each.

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

The failure pattern is not random — it maps directly to the visual properties of each tumor type in MRI scans.

**Glioma (26% detection rate)**
Gliomas are large, diffuse tumors that often occupy significant brain volume. Their irregular boundaries and strong contrast with surrounding tissue make them visually salient — closer to the kinds of "blob with clear edges" patterns a general-purpose segmentation model can latch onto. When detected, confidence scores ranged from 0.52 to 0.81 (mean 0.63), and mask sizes varied widely (357–12,648 px²), reflecting the heterogeneity of glioma morphology.

**Meningioma (3% detection rate)**
Meningiomas grow from the meninges and tend to present as well-defined but smooth, rounded masses that can be hard to distinguish from normal anatomy at the edge of the brain. The model almost entirely misses them. Only 1 image out of 39 processed yielded a detection, suggesting the model finds no recognizable visual feature to segment.

**Pituitary (0% detection rate)**
Pituitary tumors are small, located in a specific anatomical region at the base of the brain, and often appear as subtle deviations from normal pituitary tissue. Zero detections across 50 images. A general-purpose model has no concept of anatomical location — it can only respond to visual contrast, and pituitary tumors simply don't produce enough of it.

**Key takeaway**
This is classic out-of-distribution degradation: performance doesn't drop uniformly across classes, it drops *in proportion to how visually different each class is from the model's training distribution*. Gliomas happen to look vaguely like objects in natural images; pituitary tumors don't. This is why domain-specific models exist, and why evaluating a general model on a specialized domain is a useful diagnostic — not just "it fails" but *where* and *why* it fails.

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
