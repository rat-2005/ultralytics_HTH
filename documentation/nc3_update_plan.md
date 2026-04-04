# Architecture Update: nc=3 and Sweet Spot Tuning

This plan covers updating the classes to **3** and adjusting the model scaling to reach the optimal parameter target for this configuration.

## Proposed Changes

### 1. Configuration Adjustment
The number of classes will be set to **3**. Based on our parameter sweeps, we will adjust the `width_multiple` to **0.377**. This results in **3,897,562 parameters**, which is the closest stable "sweet spot" to the research paper's original 3.77M target while using the modern Ultralytics decoupled head.

#### [MODIFY] [yolov5-ghost-ca-bifpn.yaml](file:///d:/mini-project/increase_param3/ultralytics_HTH/ultralytics/cfg/models/v5/yolov5-ghost-ca-bifpn.yaml)
```yaml
nc: 3
scales:
  # [depth, width, max_channels]
  s: [0.33, 0.377, 1024] # Optimized for nc=3
```

### 2. Documentation Updates
We will update the local documentation files to reflect the new `nc=3` choice and the refined parameter count.

#### [MODIFY] [implementation_plan.md](file:///d:/mini-project/increase_param3/ultralytics_HTH/documentation/implementation_plan.md)
Update the `nc` and parameter goal mentions.

#### [MODIFY] [parameter_reduction_plan.md](file:///d:/mini-project/increase_param3/ultralytics_HTH/documentation/parameter_reduction_plan.md)
Update the scaling table and the recommended choice for `nc=3`.

## Verification Plan
1.  **Count Verification:** Run `model.info()` to verify the final parameter count is **3,897,562**.
2.  **Inference Stability:** Verify that inference still runs correctly on the webcam.
