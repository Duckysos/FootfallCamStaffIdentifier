# Submission

## Prerequisites
- Python 3.13+
- `pip` (or `uv`, optional)

## Install dependencies
### Option 1: pip
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Option 2: uv
```powershell
uv sync
```

## Run the program
From the project root:

```powershell
python src/run_pipeline.py --video data/sample.mp4 --out outputs/run2 --save-annotated
```

## Key arguments
- `--video`: input video path
- `--out`: output directory
- `--det-weights`: detector weights (default: `weights/person_det.pt`)
- `--cls-weights`: classifier weights (default: `weights/tag_cls_best.pt`)
- `--save-annotated`: also writes `annotated.mp4`

## Outputs
The run writes files in your `--out` folder:
- `predictions_frame.csv`
- `predictions_crop.csv`
- `annotated.mp4` (if `--save-annotated` is used)
