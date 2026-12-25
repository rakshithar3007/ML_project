# E-Waste Vision – Phase 4 Model Evaluation, Comparison & Explainable AI Report

## 1. Evaluation Overview

- **Dataset Classes:** `12` (`Battery_Waste`, `Glass_Waste`, `Keyboard`, `Light_Bulb`, `Medical_Waste`, `Metal_Waste`, `Mobile`, `Mouse`, `Organic_Waste`, `PCB`, `Paper_Waste`, `Plastic_Waste`)
- **Held-Out Test Samples:** `323` images (`artifacts/splits/test_manifest.csv`)
- **Evaluation Hardware:** `cpu` (`torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`)
- **Training Regime Compared:** 1 Stage A (frozen-backbone) epoch with class-weighted `CrossEntropyLoss`

## 2. Multi-Architecture Model Comparison

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Parameters | Size (MB) | Avg Latency (ms/img) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `efficientnet_b0` | `0.7585` | `0.7666` | `0.8072` | `0.7772` | `0.7548` | `4,022,920` | `15.75` | `29.017` |
| `mobilenet_v3_large` | `0.7988` | `0.8711` | `0.8601` | **`0.8416`** | `0.7891` | `4,217,404` | `16.28` | **`16.347`** |
| `resnet50` | **`0.8111`** | `0.8347` | `0.8417` | `0.8294` | **`0.8088`** | `23,532,620` | `90.07` | `78.644` |

See [model_comparison.csv](model_comparison.csv) and [model_comparison.png](model_comparison.png).

## 3. EfficientNet-B0 Class-Wise Performance & Confusion Analysis

- **Strongest Classes (F1):** `Glass_Waste` (`0.9189`, support=19), `Mouse` (`0.8889`, support=12), `Light_Bulb` (`0.8571`, support=7)
- **Weakest Classes (F1):** `Metal_Waste` (`0.5946`, support=44), `Battery_Waste` (`0.6275`, support=22), `Organic_Waste` (`0.7097`, support=15)
- **Most Frequent Confusions:**
  - `Metal_Waste` -> `Plastic_Waste` (`7` samples)
  - `Battery_Waste` -> `Mobile` (`6` samples)
  - `Medical_Waste` -> `Battery_Waste` (`5` samples)
  - `PCB` -> `Keyboard` (`5` samples)
  - `Plastic_Waste` -> `Metal_Waste` (`4` samples)

See [confusion_matrix.png](efficientnet_b0/confusion_matrix.png), [classwise_metrics.png](efficientnet_b0/classwise_metrics.png), and [classification_report.csv](efficientnet_b0/classification_report.csv).

## 4. Controlled Robustness Check (100 Test Samples, In-Memory Copies)

- `brightness_up_15pct`: `0.7800`
- `contrast_down_15pct`: `0.7600`
- `gaussian_blur_r1`: `0.7400`

## 5. Grad-CAM Explainability & Limitations

Grad-CAM overlays were generated for 3 correctly classified (`PCB`, `Mobile`, `Mouse`) and 3 incorrectly classified (`Plastic_Waste -> Medical_Waste`, `PCB -> Keyboard`, `Metal_Waste -> Plastic_Waste`) test images under `gradcam/`.

**Limitations:**
- Grad-CAM targets the final convolutional layer (`features[-1]`) at coarse spatial resolution (`7x7`), so heatmaps indicate spatially correlated regions rather than causal proof of model reasoning.
- Softmax probabilities reflect relative scores across the 12 trained classes and are not calibrated uncertainty estimates.
- All three models were compared at 1 Stage A epoch on CPU; full GPU Stage A + Stage B fine-tuning can further improve all architectures.

## 6. Recommendation for Phase 5 Deployment

Based on the measured Phase 4 metrics:
- **Recommended for Phase 5 (Current Checkpoint):** **`mobilenet_v3_large`** offers the best overall balance for a FastAPI backend—highest Macro F1 (`0.8416`), nearly 2× faster CPU inference (`16.347 ms/img` vs `29.017 ms/img` for `efficientnet_b0` and `78.644 ms/img` for `resnet50`), and compact memory footprint (`16.28 MB`).
- **Note:** If full Stage A + Stage B GPU fine-tuning is later run on the RTX 2050, re-evaluating all three fine-tuned checkpoints via `python -m ml.compare_models` is recommended before locking the production model.
