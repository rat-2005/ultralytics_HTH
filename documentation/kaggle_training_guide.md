# Kaggle Training Guide: Ghost-CA-BiFPN YOLOv5

This document explains how the custom YOLOv5 model (GhostNet + Coordinate Attention + BiFPN) is trained on Kaggle using a structured Python pipeline.

---

## 1. Overview

Training is performed on **Kaggle** to leverage free GPU resources (Tesla P100 / T4). The pipeline is a single Python script that:
1. Clones the custom repository from GitHub.
2. Prepares a filtered COCO-based dataset (3 classes).
3. Trains the model for 150 epochs.
4. Validates and exports metrics + weights.

**Key Constraints:**
- **Single GPU only** — DDP (Distributed Data Parallel) is disabled because the custom BiFPN operations cause crashes in multi-process mode.
- **Classes:** `person` (0), `zebra` (1), `mouse` (2) — mapped from COCO class IDs `{0, 22, 64}`.
- **Image Size:** 640×640.

---

## 2. Environment Setup

The script clones the `reduced_parameter` branch of the repository and installs it in editable mode:

```python
git clone -b reduced_parameter https://github.com/rat-2005/ultralytics_HTH.git /kaggle/working/ultralytics_HTH
pip install -qe /kaggle/working/ultralytics_HTH
```

**Why editable install?** This allows Kaggle to use the custom modules (`GhostBottleneckCA`, `C3CAGhost`, `BiFPN_Concat2`, `BiFPN_Concat3`, `CoordAtt`) that we added to the `ultralytics` source code.

---

## 3. Dataset Preparation

### Source Data
- **Images:** From the Kaggle dataset `sabahesaraki/2017-2017` (COCO 2017 images).
- **Labels:** From the Kaggle dataset `thejeeswaranra/labels` (COCO format `.txt` label files).

### Filtering Logic
The script filters the full COCO dataset down to only the 3 target classes:

| COCO Class ID | Mapped ID | Class Name |
| :---: | :---: | :--- |
| 0 | 0 | person |
| 22 | 1 | zebra |
| 64 | 2 | mouse |

### Person Class Quota
To prevent the `person` class from dominating the dataset (since it appears in ~40% of COCO), the script enforces a **quota system**:
- **Training:** Max 6,000 person-only images.
- **Validation:** Max 600 person-only images.
- Images containing `zebra` or `mouse` are **always** kept, regardless of the person quota.

### Output Structure
```
/kaggle/working/dataset/
├── images/
│   ├── train/    # Symlinked .jpg files
│   └── val/
├── labels/
│   ├── train/    # Remapped .txt label files
│   └── val/
```

A `data.yaml` is generated automatically:
```yaml
path: /kaggle/working/dataset
train: images/train
val: images/val
nc: 3
names: [person, zebra, mouse]
```

---

## 4. Training Configuration

### Model Architecture
The model YAML is loaded from the cloned repo:
```
ultralytics/cfg/models/v5/yolov5-ghost-ca-bifpn.yaml
```
- **nc:** 3
- **width_multiple:** 0.377 (optimized sweet spot → ~3.9M parameters)
- **depth_multiple:** 0.33

### Hyperparameters

| Parameter | Value | Purpose |
| :--- | :--- | :--- |
| `epochs` | 150 | Total training epochs |
| `imgsz` | 640 | Input image resolution |
| `batch` | 32 | Batch size per GPU |
| `device` | 0 | Single GPU (no DDP) |
| `patience` | 25 | Early stopping patience |
| `save_period` | 5 | Checkpoint save interval |

### Learning Rate Schedule

| Parameter | Value |
| :--- | :--- |
| `lr0` | 0.01 |
| `lrf` | 0.01 |
| `momentum` | 0.937 |
| `weight_decay` | 0.0005 |
| `warmup_epochs` | 3 |
| `warmup_momentum` | 0.8 |
| `cos_lr` | True (Cosine annealing) |

### Data Augmentation

| Augmentation | Value | Description |
| :--- | :--- | :--- |
| `mosaic` | 1.0 | Mosaic augmentation (always on) |
| `copy_paste` | 0.3 | Copy-paste augmentation probability |
| `mixup` | 0.1 | MixUp augmentation probability |
| `degrees` | 10.0 | Random rotation range |
| `fliplr` | 0.5 | Horizontal flip probability |
| `scale` | 0.5 | Random scale factor |
| `hsv_h` | 0.015 | Hue shift |
| `hsv_s` | 0.7 | Saturation shift |
| `hsv_v` | 0.4 | Value (brightness) shift |

### Loss Weights

| Loss Component | Weight | Description |
| :--- | :--- | :--- |
| `box` | 0.05 | Bounding box regression loss |
| `cls` | 0.3 | Classification loss |
| `dfl` | 1.5 | Distribution Focal Loss |

---

## 5. DDP Crash Fix

The custom `BiFPN_Concat2` and `BiFPN_Concat3` modules use learnable weight parameters that cause issues with PyTorch's Distributed Data Parallel (DDP). To avoid this:

```python
# Disable DDP environment variables
for var in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
    os.environ.pop(var, None)

# Use single GPU
device = 0
```

This ensures training runs on a **single GPU** without subprocess spawning.

---

## 6. Validation & Metrics Export

After training completes, the script runs validation and exports:

### Metrics Extraction
A custom `_safe_get()` helper function handles differences in how metrics are returned across Ultralytics versions:
- Some versions return per-class arrays.
- Some custom forks return scalars.
- The helper safely handles both cases.

### Exported Outputs

| File | Description |
| :--- | :--- |
| `best_weights.pt` | Best model weights (copied to `/kaggle/working/`) |
| `final_class_metrics.csv` | Per-class mAP50, mAP50-95, Precision, Recall |
| `IndoorNav_Results.zip` | Full training run (plots, logs, weights) |

### Metrics CSV Format
```
Class,mAP50,mAP50-95,Precision,Recall
person,0.xxxx,0.xxxx,0.xxxx,0.xxxx
zebra,0.xxxx,0.xxxx,0.xxxx,0.xxxx
mouse,0.xxxx,0.xxxx,0.xxxx,0.xxxx
ALL,0.xxxx,0.xxxx,0.xxxx,0.xxxx
```

---

## 7. How to Run on Kaggle

### Step 1: Create a New Kaggle Notebook
1. Go to [kaggle.com/code](https://www.kaggle.com/code) → **New Notebook**.
2. Set **Accelerator** to **GPU** (Settings → Accelerator → GPU T4 ×2 or P100).
3. Set **Internet** to **On** (Settings → Internet → On).

### Step 2: Add Required Datasets
Add these datasets to the notebook:
- `sabahesaraki/2017-2017` (COCO 2017 images)
- `thejeeswaranra/labels` (Custom COCO labels)

### Step 3: Paste and Run the Training Script
Paste the full training script into a single cell and run it. The pipeline is fully automated:
```
🚀 Started → Setup → Dataset Prep → Training (150 epochs) → Validation → Export
```

### Step 4: Download Results
After completion, download from the **Output** tab:
- `best_weights.pt` — Your trained model.
- `IndoorNav_Results.zip` — Full training artifacts.
- `final_class_metrics.csv` — Performance metrics.

---

## 8. Post-Training: Using Trained Weights Locally

After downloading `best_weights.pt` from Kaggle, update `run_webcam.py`:

```python
# Change this line:
model = YOLO('ultralytics/cfg/models/v5/yolov5-ghost-ca-bifpn.yaml')

# To this:
model = YOLO('path/to/best_weights.pt')
```

Then run:
```bash
python run_webcam.py
```

The model will now perform real-time 3-class detection (person, zebra, mouse) using your webcam.
