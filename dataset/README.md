# Clean MVTec `metal_nut` YOLO Dataset (`dataset/`)

Deterministic, leakage-free YOLO object-detection dataset derived from the **MVTec AD `metal_nut`** category with pixel-level ground-truth masks converted to normalized YOLO bounding boxes.

## Split Summary (Verified Zero Cross-Split Overlap)

| Split | Normal (`good`) | Defective (`bent`, `color`, `flip`, `scratch`) | Total Images |
| :--- | ---: | ---: | ---: |
| `train` | 176 | 65 | **241** |
| `val` | 44 | 14 | **58** |
| `test` | 22 | 14 | **36** |
| **Total** | **242** | **93** | **335** |

## Directory Structure

```text
dataset/
├── data.yaml               # Portable YOLO dataset config (single class: 0 = defect)
├── images/
│   ├── train/              # 241 PNG images
│   ├── val/                # 58 PNG images
│   └── test/               # 36 PNG images
└── labels/
    ├── train/              # 241 YOLO .txt label files (empty for normal images)
    ├── val/                # 58 YOLO .txt label files
    └── test/               # 36 YOLO .txt label files
```

## Annotation Format

Each `.txt` file uses standard YOLO format (`<class_id> <x_center> <y_center> <width> <height>`, normalized to `[0, 1]`):
- Class `0`: `defect`
- Normal (`good`) samples have empty `.txt` label files (background-only negatives).
