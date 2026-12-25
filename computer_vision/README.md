# E-Waste Vision – Computer Vision Track (CV-1)

## 1. Architecture Overview

`computer_vision/` is a modular pipeline for real-time object detection and virtual segregation, kept completely separate from the existing Phase 1–8 classification backend (`backend/`) and Manus frontend (`client/`).

```text
computer_vision/
├── annotations/
│   ├── dataset_audit.py         # Audits images, formats, duplicates, and label types
│   ├── validate_annotations.py  # Validates YOLO bounding boxes and class IDs
│   └── README.md                # CVAT/Roboflow annotation guide
├── camera/
│   ├── camera_capture.py        # OpenCV VideoCapture prototype & camera probing
│   └── frame_processor.py       # Frame validation, resizing, RGB/BGR, skip, FPS
├── datasets/
│   └── e_waste_detection/
│       └── dataset.yaml         # 12-class YOLO configuration template
├── models/                      # Reserved for CV-2 YOLO weights
├── reports/                     # Generated audit & validation JSON reports
├── runs/                        # Reserved for CV-2 training runs
├── tests/
│   └── test_cv1_foundation.py   # Automated CV-1 unit & validation tests
└── README.md
```

## 2. Dataset Findings

- **Images:** `2,157` total (`640x640`, `JPG`, `0` corrupt, `0` exact duplicates)
- **Classes (`12`):** `Battery_Waste`, `Glass_Waste`, `Keyboard`, `Light_Bulb`, `Medical_Waste`, `Metal_Waste`, `Mobile`, `Mouse`, `Organic_Waste`, `PCB`, `Paper_Waste`, `Plastic_Waste`
- **Annotations:** Mixed YOLO bounding-box (`752` lines) and YOLO polygon segmentation (`1,407` lines), plus `4` empty label files and `6` multi-object images.

## 3. Environment Setup (Windows PowerShell)

Reuses `backend/.venv` (Python 3.11.9, PyTorch `2.16.0+cpu`, Torchvision `0.29.2+cpu`, OpenCV `5.1.0`, Ultralytics `8.4.255`, NumPy, Pillow):

```powershell
cd "d:\ml frontend"
.\backend\.venv\Scripts\Activate.ps1
```

## 4. Running CV-1 Tools (Windows PowerShell)

```powershell
# 1. Run dataset audit (saves reports/dataset_audit_report.json)
python -m computer_vision.annotations.dataset_audit

# 2. Validate YOLO annotations (saves reports/annotation_validation_report.json)
python -m computer_vision.annotations.validate_annotations

# 3. Probe available webcams
python -m computer_vision.camera.camera_capture --probe

# 4. Run local camera preview (press 'q' or ESC to exit)
python -m computer_vision.camera.camera_capture --camera-index 0 --width 640 --height 480

# 5. Run CV-1 automated tests
pytest computer_vision/tests -v
```

## 5. Known Limitations

- **CPU PyTorch Build:** `torch.cuda.is_available()` is `False` (`torch 2.16.0+cpu`). For RTX 2050 GPU training in CV-2, install a CUDA-enabled PyTorch wheel in `backend/.venv`.
- **Mixed Annotation Format:** `1,407` label lines use polygon segmentation (`>5` tokens) rather than 5-token bounding boxes; normalize/convert or re-export as YOLO detection labels before CV-2 training.
- **No Physical Webcam Detected:** Camera probing (`index 0..2`) found no connected webcam in this environment; `CameraCapture` was tested with mocked/diagnostic paths and `FrameProcessor` with image tensors.
