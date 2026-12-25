# Annotation Preparation & Validation Workflow (CVAT / Roboflow)

## YOLO Bounding-Box Format

Each image `<name>.jpg` requires a matching `<name>.txt` file with one object per line:

```text
<class_id> <x_center> <y_center> <width> <height>
```

- `class_id`: Integer `0..11` matching `computer_vision/datasets/e_waste_detection/dataset.yaml`
- `x_center`, `y_center`, `width`, `height`: Normalized floats in `[0.0, 1.0]` relative to image width and height

## Dataset Findings & Required Preparation Before CV-2

Auditing the downloaded dataset (`data.yaml`, `train/`, `valid/`, `test/`) shows:
- `752` standard 5-token bounding-box lines
- `1,407` polygon segmentation lines (`> 5` tokens per line)
- `4` empty label files (background/unlabeled)
- `6` multi-object images (all in `train`)

Before YOLO object-detection training in **CV-2**, either:
1. Convert the `1,407` polygon segmentation masks to axis-aligned bounding boxes (or export from Roboflow/CVAT in **YOLOv8 Object Detection** format), and
2. Manually annotate multi-object scenes (in CVAT or Roboflow) if your target camera use case requires detecting multiple overlapping e-waste items per frame.
