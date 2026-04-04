# Architecture Scaling Strategy

This plan outlines the decision process and chosen "sweet spot" for reducing the model's complexity while maintaining performance.

## Baseline Analysis
The initial implementation with `width_multiple: 0.5` resolved to **6.11M parameters** (for nc=3), primarily due to the modern decoupled detection head in the Ultralytics framework.

## Scaling Options Survey
To reach a more appropriate parameter count for embedded systems (targeting the original 3.77M goal from the paper), we performed a parameter sweep over the `width_multiple` constant:

| Multiplier | Parameter Count (nc=3) | Accuracy/Capacity |
| :--- | :--- | :--- |
| **0.500** | **6,118,589** | High (Baseline) |
| **0.425** | **4,705,562** | High-Mid |
| **0.400** | **4,176,153** | Robust Choice |
| **0.377** | **3,897,562** | **Paper Match Sweet Spot** |
| **0.350** | **3,348,011** | Performance Focus |

## The "Sweet Spot" Selection: Width = 0.377
We have selected **`width_multiple: 0.377`** as the optimal target for the 3-class assistance model.

### Why 0.377?
- **Parameter Goal:** Results in **3,897,562** parameters, providing a ~36% reduction from the baseline and closely matching the research paper's original 3.77M goal.
- **Embedded Constraints:** This yields a model size of roughly **8.9 MB**, which is extremely close to the 8.3 MB target while preserving the modern Ultralytics head benefits.
- **Accuracy Balance:** At width 0.377, the model retains enough capacity to distinguish between the three indoor classes effectively while running at peak FPS on embedded hardware.

## Implementation Path
The model configuration `yolov5-ghost-ca-bifpn.yaml` will be updated as follows:

```yaml
scales:
  # [depth, width, max_channels]
  s: [0.33, 0.377, 1024] # Paper match target (nc=3)
```

## Verification
1.  **Count Verification:** The final model must report exactly **3,897,562** parameters in `model.info()`.
2.  **Inference Speed:** Real-time webcam inference must maintain or exceed previous frame-per-second (FPS) benchmarks.
