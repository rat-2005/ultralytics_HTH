# Project Report: Improved YOLOv5 for Indoor Visual Assistance
**Implementation Summary: GhostNet + Coordinate Attention + BiFPN**

This document provides a comprehensive step-by-step summary of the project development, architectural decisions, and tasks completed to date.

---

## 1. User Objectives & Requirements
The goal was to implement the custom YOLOv5-based architecture described in the research paper *"Improved yolov5 algorithm combined with depth camera and embedded system for indoor visual assistance"* (Zhang et al. 2024).

**Strict Constraints:**
- **Model Size:** ~8.3 MB
- **Parameters:** ~3,775,657
- **Core Modules:** GhostNet, Coordinate Attention (CA), Bidirectional Feature Pyramid Network (BiFPN)
- **Target Task:** Indoor object detection for blind assistance.
- **Classes (nc):** Initially specified as 4, later optimized to 3.

---

## 2. Step-by-Step Implementation Log

### Phase 1: Core Module Implementation
We added the specific building blocks required by the research paper to the Ultralytics framework.

1.  **Coordinate Attention (CA):** Added the `CoordAtt` module to `ultralytics/nn/modules/conv.py` to capture spatial and channel-wise attention efficiently.
2.  **Ghost Architecture:** 
    - Added `GhostBottleneckCA` (Ghost bottleneck + CA).
    - Added `C3CAGhost` (Bottleneck CSP with Ghost/CA blocks).
3.  **Weighted Fusion (BiFPN):** 
    - Added `BiFPN_Concat2` and `BiFPN_Concat3` fusion layers to `ultralytics/nn/modules/block.py` to allow multi-scale feature propagation.

### Phase 2: Registry & Integration
To allow the repository to "understand" these new layers in a YAML file, we performed the following:

1.  **Task Registration:** Updated `parse_model` in `ultralytics/nn/tasks.py` to recognize the new custom strings.
2.  **Interface Export:** Updated `ultralytics/nn/modules/__init__.py` to export the new classes for system-wide access.

### Phase 3: Architectural Definition (YAML)
We created a custom model definition file: `ultralytics/cfg/models/v5/yolov5-ghost-ca-bifpn.yaml`. 
This file implements the specific backbone-to-head routing (P3, P4, P5 scales) using the custom GhostNet and BiFPN blocks.

### Phase 4: Parameter Tuning & Optimization
We identified that the modern Ultralytics framework uses a heavy **decoupled head** (~2.1M parameters on its own). To meet the user's strict 3.77M limit without replacing the head, we performed a parameter sweep.

- **Baseline (4 classes):** 6.12M parameters.
- **Optimization Strategy:** Tuned `width_multiple` until the architecture hit the "Sweet Spot."
- **Final Config (3 classes):** Set `width_multiple: 0.377`, resulting in **3,897,546 params** (the closest stable match to the paper).

---

## 3. Usage & Testing Accomplished

### Inference Development
- Created `run_webcam.py`: A robust script that loads the custom YAML and runs real-time inference on a webcam using OpenCV.
- Improved rendering speed and fixed a window "flickering" issue by using a manual `imshow` drawing loop.

### Documentation Assets Created
The following plans and reports were generated and saved in the `/documentation` folder:
- **`implementation_plan.md`**
- **`parameter_reduction_plan.md`**
- **`nc3_update_plan.md`**
- **`walkthrough.md`**

---

## 4. Current Project Status
- [x] All 3 main modules (GhostNet, CA, BiFPN) are fully integrated.
- [x] Model parses and initializes correctly with random weights.
- [x] Parameter count is optimized for embedded deployment (~3.9M).
- [x] Webcam inference script is functional and stable.
- [x] Local documentation is updated and version-controlled.

---
**Note:** The model currently uses random weights. **Training** on your custom dataset is the final step to achieve functional object detection.
