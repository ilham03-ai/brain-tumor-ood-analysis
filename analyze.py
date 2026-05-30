#!/usr/bin/env python3
import io
import json
import base64
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

RESULTS_FILE = Path(__file__).parent / "raw_results.json"
OUTPUT_DIR = Path(__file__).parent / "plots"
OUTPUT_DIR.mkdir(exist_ok=True)

CLASSES = ["glioma", "meningioma", "pituitary"]
COLORS = {"glioma": "#e74c3c", "meningioma": "#3498db", "pituitary": "#2ecc71"}

data = json.loads(RESULTS_FILE.read_text())


def parse_class(entries):
    ok = [e for e in entries if e["result"]["ok"]]
    detected = [e for e in ok if e["result"]["data"][0]["predictions"]["predictions"]]
    missed = [e for e in ok if not e["result"]["data"][0]["predictions"]["predictions"]]
    all_preds = [p for e in detected for p in e["result"]["data"][0]["predictions"]["predictions"]]
    return {
        "ok": len(ok),
        "detected": len(detected),
        "missed": len(missed),
        "detection_rate": len(detected) / max(len(ok), 1),
        "fn_rate": len(missed) / max(len(ok), 1),
        "confidences": [p["confidence"] for p in all_preds],
        "mask_sizes": [p["width"] * p["height"] for p in all_preds],
        "det_counts": [len(e["result"]["data"][0]["predictions"]["predictions"]) for e in detected],
        "detected_entries": detected,
        "missed_entries": missed,
    }


stats = {cls: parse_class(data[cls]) for cls in CLASSES}


# ── Figure 1: overview dashboard ──────────────────────────────────────────────
fig = plt.figure(figsize=(16, 10))
fig.patch.set_facecolor("#0f0f0f")
gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

ax_det = fig.add_subplot(gs[0, 0])
ax_fn  = fig.add_subplot(gs[0, 1])
ax_conf = fig.add_subplot(gs[0, 2])
ax_size = fig.add_subplot(gs[1, 0])
ax_summary = fig.add_subplot(gs[1, 1:])

for ax in [ax_det, ax_fn, ax_conf, ax_size, ax_summary]:
    ax.set_facecolor("#1a1a1a")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

# detection rate
det_rates = [stats[c]["detection_rate"] * 100 for c in CLASSES]
bars = ax_det.bar(CLASSES, det_rates, color=[COLORS[c] for c in CLASSES], width=0.5)
ax_det.set_title("Detection Rate (%)", color="white", fontsize=11, pad=8)
ax_det.set_ylim(0, 40)
ax_det.yaxis.label.set_color("white")
for bar, val in zip(bars, det_rates):
    ax_det.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.0f}%", ha="center", va="bottom", color="white", fontsize=10, fontweight="bold")
ax_det.set_xticklabels(CLASSES, color="white")

# false negative rate
fn_rates = [stats[c]["fn_rate"] * 100 for c in CLASSES]
bars = ax_fn.bar(CLASSES, fn_rates, color=[COLORS[c] for c in CLASSES], width=0.5)
ax_fn.set_title("False Negative Rate (%)", color="white", fontsize=11, pad=8)
ax_fn.set_ylim(0, 115)
for bar, val in zip(bars, fn_rates):
    ax_fn.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.0f}%", ha="center", va="bottom", color="white", fontsize=10, fontweight="bold")
ax_fn.set_xticklabels(CLASSES, color="white")

# confidence box plot — only classes with real detections
conf_classes = [c for c in CLASSES if stats[c]["confidences"]]
conf_data = [stats[c]["confidences"] for c in conf_classes]
if conf_data:
    bp = ax_conf.boxplot(conf_data, tick_labels=conf_classes, patch_artist=True,
                         medianprops=dict(color="white", linewidth=2))
    for patch, cls in zip(bp["boxes"], conf_classes):
        patch.set_facecolor(COLORS[cls])
        patch.set_alpha(0.7)
    for element in ["whiskers", "caps", "fliers"]:
        for item in bp[element]:
            item.set_color("#888")
    ax_conf.set_xticklabels(conf_classes, color="white")
else:
    ax_conf.text(0.5, 0.5, "no detections", ha="center", va="center",
                 color="#888", transform=ax_conf.transAxes)
ax_conf.set_title("Confidence Score (when detected)", color="white", fontsize=11, pad=8)
ax_conf.set_ylim(0, 1)
ax_conf.axhline(0.5, color="#555", linestyle="--", linewidth=0.8)

# mask size scatter
for cls in CLASSES:
    sizes = stats[cls]["mask_sizes"]
    if sizes:
        jitter = np.random.uniform(-0.15, 0.15, len(sizes))
        x_pos = CLASSES.index(cls)
        ax_size.scatter([x_pos + j for j in jitter], sizes,
                        color=COLORS[cls], alpha=0.6, s=40, edgecolors="none")
ax_size.set_title("Detected Mask Size (w×h px)", color="white", fontsize=11, pad=8)
ax_size.set_xticks(range(len(CLASSES)))
ax_size.set_xticklabels(CLASSES, color="white")

# summary table
ax_summary.axis("off")
col_labels = ["Class", "Processed", "Detected", "Det. Rate", "FN Rate", "Mean Conf"]
table_data = []
for cls in CLASSES:
    s = stats[cls]
    mean_conf = f"{sum(s['confidences'])/len(s['confidences']):.3f}" if s["confidences"] else "—"
    table_data.append([
        cls,
        str(s["ok"]),
        str(s["detected"]),
        f"{s['detection_rate']*100:.0f}%",
        f"{s['fn_rate']*100:.0f}%",
        mean_conf,
    ])
table = ax_summary.table(
    cellText=table_data,
    colLabels=col_labels,
    loc="center",
    cellLoc="center",
)
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.2)
for (row, col), cell in table.get_celld().items():
    cell.set_facecolor("#1a1a1a" if row > 0 else "#2a2a2a")
    cell.set_text_props(color="white")
    cell.set_edgecolor("#444")
    if row > 0:
        cls = CLASSES[row - 1]
        cell.set_facecolor(COLORS[cls] + "22")
ax_summary.set_title("Summary", color="white", fontsize=11, pad=8)

fig.suptitle(
    "General-Purpose Segmentation Model — Brain Tumor OOD Failure Analysis",
    color="white", fontsize=13, fontweight="bold", y=0.98
)

out = OUTPUT_DIR / "overview.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"saved: {out}")


# ── Figure 2: sample detections (glioma only — only class with enough hits) ──
detected_glioma = stats["glioma"]["detected_entries"]
sample = detected_glioma[:min(6, len(detected_glioma))]

if sample:
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.patch.set_facecolor("#0f0f0f")
    fig.suptitle("Glioma — Sample Detections (general-purpose model)", color="white", fontsize=12, fontweight="bold")

    for i, (ax, entry) in enumerate(zip(axes.flat, sample)):
        ax.set_facecolor("#1a1a1a")
        img_b64 = entry["result"]["data"][0]["annotated_image"]
        img = Image.open(io.BytesIO(base64.b64decode(img_b64)))
        ax.imshow(img)
        preds = entry["result"]["data"][0]["predictions"]["predictions"]
        conf = preds[0]["confidence"] if preds else 0
        ax.set_title(f"{entry['image']}\nconf: {conf:.3f}", color="white", fontsize=8)
        ax.axis("off")

    for ax in axes.flat[len(sample):]:
        ax.set_visible(False)

    out = OUTPUT_DIR / "glioma_detections.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"saved: {out}")


# ── Figure 3: failure cases breakdown ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor("#0f0f0f")
fig.suptitle("Failure Mode Breakdown per Class", color="white", fontsize=12, fontweight="bold")

for ax, cls in zip(axes, CLASSES):
    ax.set_facecolor("#1a1a1a")
    s = stats[cls]
    detected = s["detected"]
    missed = s["missed"]
    wedge_sizes = [detected, missed]
    wedge_labels = [f"Detected\n{detected}", f"Missed\n{missed}"]
    wedge_colors = [COLORS[cls], "#444"]

    if detected == 0:
        ax.pie([1], labels=["0% detected\n(complete failure)"],
               colors=["#444"], textprops={"color": "white"}, startangle=90)
    else:
        ax.pie(wedge_sizes, labels=wedge_labels, colors=wedge_colors,
               autopct="%1.0f%%", textprops={"color": "white"},
               startangle=90, pctdistance=0.75)
    ax.set_title(cls, color="white", fontsize=12, fontweight="bold")

out = OUTPUT_DIR / "failure_breakdown.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"saved: {out}")

print(f"\nAll plots saved to {OUTPUT_DIR}")
print("\n── Key findings ──")
for cls in CLASSES:
    s = stats[cls]
    print(f"{cls}: {s['detected']}/{s['ok']} detected ({s['detection_rate']*100:.0f}%), FN rate {s['fn_rate']*100:.0f}%")
