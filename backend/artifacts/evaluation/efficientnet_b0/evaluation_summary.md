# EfficientNet-B0 Held-Out Test Evaluation Summary

- **Checkpoint:** `D:\ml frontend\backend\models\efficientnet_b0\best_model.pth`
- **Device:** `cpu`
- **Test Samples:** 323 across 12 classes
- **Overall Accuracy:** 0.7585 (75.85%)
- **Macro Precision / Recall / F1:** 0.7666 / 0.8072 / 0.7772
- **Weighted Precision / Recall / F1:** 0.7707 / 0.7585 / 0.7548
- **Average Inference Latency:** 94.993 ms/image
- **Parameters / Size:** 4,022,920 / 15.75 MB

## Strongest Classes (by F1-Score)
- `Glass_Waste`: F1=0.9189 (support=19)
- `Mouse`: F1=0.8889 (support=12)
- `Light_Bulb`: F1=0.8571 (support=7)

## Weakest Classes (by F1-Score)
- `Metal_Waste`: F1=0.5946 (support=44)
- `Battery_Waste`: F1=0.6275 (support=22)
- `Organic_Waste`: F1=0.7097 (support=15)

## Most Frequently Confused Pairs
- `Metal_Waste` -> `Plastic_Waste` (7 samples)
- `Battery_Waste` -> `Mobile` (6 samples)
- `Medical_Waste` -> `Battery_Waste` (5 samples)
- `PCB` -> `Keyboard` (5 samples)
- `Plastic_Waste` -> `Metal_Waste` (4 samples)

## Controlled Robustness Check (In-Memory Perturbations)
- `brightness_up_15pct`: accuracy=0.7800
- `contrast_down_15pct`: accuracy=0.7600
- `gaussian_blur_r1`: accuracy=0.7400