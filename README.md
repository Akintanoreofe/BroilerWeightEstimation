# Broiler Weight Estimation

**Non-contact broiler weight estimation from poultry-house video, using a foundation-model teacher distilled into a lightweight YOLOv8 segmentation student that runs on a Raspberry Pi.**

> Forked from [ganhao89/BroilerWeightEstimation](https://github.com/ganhao89/BroilerWeightEstimation), which builds on [AminNasiri63/BroilerWeightEstimation](https://github.com/AminNasiri63/BroilerWeightEstimation).

---

## Overview

Earlier versions of this project segmented broilers with classical Otsu thresholding. That is cheap, but it is sensitive to lighting, litter colour and touching birds. Large foundation segmentation models such as **SAM 3** handle these cases much better, but they are far too heavy for an edge device in a poultry house.

This repository uses **knowledge distillation** to get both:

1. A **teacher** (SAM 3, or Grounded SAM 2) automatically labels broiler and feeder masks in high-resolution (3840 × 2160) farm videos. This replaces manual mask annotation.
2. The teacher's masks are converted into a YOLO segmentation dataset, and a small **student** (YOLOv8n-seg, ~3.4 M parameters) is trained to reproduce them.
3. The student runs on a **Raspberry Pi** (NCNN export). Each segmented bird is calibrated to centimetres with the feeder (known 35.56 cm / 14 in diameter), sliced into cylinders to estimate its volume, and converted to weight with a **mass equation fitted against scale readings**.

---

## Demo

<p align="center"><img src="docs/figures/weight_demo.gif" width="640" alt="Per-bird weight estimates overlaid on poultry-house video"></p>

*Weight estimates (kg) shown on individual birds in the pen. [Download the MP4](docs/figures/weight_demo.mp4).*

---

## Knowledge distillation pipeline

```mermaid
flowchart LR
    subgraph T["1 · Teacher labelling (offline, GPU / MacBook)"]
        direction TB
        V["Farm videos<br/>3840×2160"] --> S["Frame sampling<br/>uniform / random / motion"]
        S --> P["Stage 1: pen crop<br/>prompt: 'animal pen'"]
        P --> M["Stage 2: teacher masks<br/>SAM 3 or Grounded SAM 2<br/>classes: broiler, feeder"]
    end

    subgraph D["2 · Dataset building"]
        direction TB
        Y["Masks → YOLO polygons<br/>(polygon-fidelity check)"] --> SP["Train / val split<br/>by video"]
    end

    subgraph ST["3 · Student training"]
        direction TB
        TR["Fine-tune YOLOv8n-seg<br/>(COCO pretrained)"] --> EV["Student vs teacher<br/>mask IoU · count agreement · latency"]
    end

    subgraph E["4 · Edge deployment"]
        direction TB
        EX["Export NCNN / ONNX"] --> PI["Raspberry Pi<br/>real-time segmentation"]
    end

    subgraph W["5 · Weight estimation"]
        direction TB
        C["Feeder → pixel-to-cm"] --> SL["Slice volume model"]
        SL --> MA["Fitted mass equation<br/>m = a·V^b"]
        MA --> KG["Weight (kg)"]
    end

    M --> Y
    SP --> TR
    EV --> EX
    PI --> C
    FL["FlockLabel export<br/>scale weights + bird boxes"] -. fit & validate .-> MA

    classDef teacher fill:#e8eefc,stroke:#3b5bdb,color:#1b1b1b
    classDef student fill:#e6f6ec,stroke:#2b8a3e,color:#1b1b1b
    classDef weight fill:#fff4e0,stroke:#e67700,color:#1b1b1b
    class V,S,P,M teacher
    class TR,EV,EX,PI student
    class C,SL,MA,KG weight
```

**Why the two-stage teacher?** At 4K, the birds take up only a small part of the frame. The teacher first finds and crops the pen, which holds the scale, feeder and chickens. It then segments inside the crop at full resolution and pastes the masks back into full-frame coordinates. This gives much cleaner masks than prompting the whole frame.

**Why split by video?** Neighbouring frames from the same video are near-duplicates. Splitting by video (or folder) keeps them from leaking between train and validation, so the student's validation scores stay honest.

**Mask IoU is not enough.** The student is judged on two things: how well its masks match the teacher's, and how well its masks work for **weight estimation** against scale readings. Small boundary differences can shift volume noticeably.

---

## Slicing and volume estimation

<p align="center"><img src="docs/figures/slicing_volume.png" width="900" alt="Slicing and volume estimation, from segmentation masks to the final weight estimate"></p>

*Example from validation video `v00034_20251007_042050.mp4`, frame 7. (1) Teacher/student masks for broilers and the feeder. (2) The bird on the scale. (3) The bird's mask rotated so the body axis is horizontal. (4) The mask cut into 5 slices; yellow lines mark where each slice's diameter is measured. (5) The resulting cylinders. (6) The final equation's numbers: 1.164 kg estimated vs 1.150 kg on the scale (+1.2%).*

The weight of each selected bird is estimated from its 2D mask:

1. **Calibrate.** Fit the feeder mask (convex hull, so a bird covering the rim is tolerated). Since its real diameter is 35.56 cm, `p = 35.56 / diameter_px` gives centimetres per pixel. The camera is fixed, so the median over the video is used.
2. **Align.** Rotate the bird mask so its body axis is horizontal.
3. **Slice.** Split the occupied columns into *n* equal groups. Each group is a cylinder with diameter *dᵢ* (the mask's vertical span at the group's middle column) and length *wᵢ*.
4. **Volume.** V = π · Σᵢ (dᵢ·p / 2)² · wᵢ·p  (cm³). Cross-sections are assumed circular, because a top-view camera cannot measure depth.
5. **Mass.** Instead of guessing a density, the full mass equation **m = a · Vᵇ** is fitted against the FlockLabel scale readings. The fit also searches over mask boundary offset, head/tail trimming, slice count and calibration method. Errors are reported with leave-one-event-out and nested cross-validation.

See [`broilerseg/docs/method.md`](broilerseg/docs/method.md) and [`broilerseg/docs/methodology.pdf`](broilerseg/docs/methodology.pdf) for the equations and derivations.

---

## Repository structure

```
├── broilerseg/      # Distillation package (teacher labelling, YOLO student, volume, mass model, viz)
│   ├── notebooks/   # 01 teacher + weight · 02 distillation · 03 student + weight
│   ├── docs/        # method.md, methodology.pdf, raspberry_pi.md, data_formats.md
│   └── src/broilerseg/
├── flocklabel/      # Separate GUI for labelling bird boxes and scale weights in videos
├── src/             # Original classical (Otsu) pipeline, kept as a baseline
├── tests/           # Tests for the classical pipeline
└── docs/figures/    # Figures used in this README
```

---

## Quick start

```bash
git clone https://github.com/Akintanoreofe/BroilerWeightEstimation.git
cd BroilerWeightEstimation/broilerseg
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
```

Run the notebooks in order:

| Notebook | Purpose | Input |
|---|---|---|
| [`01_sam3_segmentation_and_weight.ipynb`](broilerseg/notebooks/01_sam3_segmentation_and_weight.ipynb) | Teacher masks → fitted mass equation → weights | FlockLabel export |
| [`02_sam3_to_yolov8_distillation.ipynb`](broilerseg/notebooks/02_sam3_to_yolov8_distillation.ipynb) | Auto-label videos, build the YOLO dataset, train and export the student | Folder of videos |
| [`03_yolo_segmentation_and_weight.ipynb`](broilerseg/notebooks/03_yolo_segmentation_and_weight.ipynb) | Student masks → weights, comparison with the teacher, Pi files | Saved model + FlockLabel export |

Set `DRY_RUN = True` in the first cell to try any notebook on generated demo data without models or a GPU. For long runs, use the command line instead:

```bash
broilerseg label  /path/videos  labels/ --frames-per-video 20
broilerseg build  labels/  yolo_ds/
broilerseg train  yolo_ds/data.yaml --epochs 100
broilerseg export runs/broilerseg/student/weights/best.pt
```

**Teacher choice:** `sam3` (gated, request access on [Hugging Face](https://huggingface.co/facebook/sam3)) or `grounded_sam2` (public). Both run on Apple-silicon Macs through the Hugging Face `transformers` port. See [`broilerseg/README.md`](broilerseg/README.md) for full package documentation and [`broilerseg/docs/raspberry_pi.md`](broilerseg/docs/raspberry_pi.md) for deployment.

---

## Validation data: FlockLabel

[`flocklabel/`](flocklabel/README.md) is a standalone GUI for building the validation dataset. You mark the bird on the scale with a bounding box and record the scale reading. `broilerseg` only reads its exports. The box picks which segmented bird is being weighed, and the reading is the ground truth for fitting and evaluating the mass equation.

---

## Classical baseline

The original learning-free pipeline (two-stage Otsu segmentation, template matching, feeder-ellipse calibration) is still in [`src/`](src/) for comparison:

```bash
pip install -r requirements.txt
python src/main.py --video PATH_OR_DIR --segmenter otsu2 --n-slices 20 --cross-section circular --out results/
```

Its full documentation, including legacy configuration and the validation walkthrough, is in [`src/README_classical_pipeline.md`](src/README_classical_pipeline.md).

---

## Limitations

- **Depth is assumed, not measured.** Circular cross-sections are inferred from a top view. The fitted coefficient *a* absorbs constant shape and perspective effects, but posture still adds variance.
- **The student inherits the teacher's errors.** Teacher masks are pseudo-labels; review the teacher galleries and "suspect" frames in Notebook 2.
- **Scale association.** A bird inside the FlockLabel box is not guaranteed to be the only weight on the scale. Occlusion, multiple birds and clipping can invalidate a reading.

---

## License

MIT. SAM 3 is under Meta's SAM License; acknowledge it if you use it in publications.
