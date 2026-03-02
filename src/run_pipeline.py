import argparse
import csv
import os
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class CropPreset:
    name: str
    y1: float
    y2: float
    xpad: float


FRAME_RE = re.compile(r".*")  # not used, kept for future


def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def crop_from_box(x1: int, y1: int, x2: int, y2: int, W: int, H: int,
                  y1_frac: float, y2_frac: float, x_pad_frac: float):
    w = x2 - x1
    h = y2 - y1
    cx1 = int(x1 + x_pad_frac * w)
    cx2 = int(x2 - x_pad_frac * w)
    cy1 = int(y1 + y1_frac * h)
    cy2 = int(y1 + y2_frac * h)

    cx1 = clamp(cx1, 0, W - 1)
    cx2 = clamp(cx2, 0, W - 1)
    cy1 = clamp(cy1, 0, H - 1)
    cy2 = clamp(cy2, 0, H - 1)

    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return (cx1, cy1, cx2, cy2)


def smooth_binary(seq: List[int], window: int, k: int) -> List[int]:
    """Return 1 if at least k positives in last window frames."""
    out = []
    running = 0
    q = []
    for v in seq:
        q.append(v)
        running += v
        if len(q) > window:
            running -= q.pop(0)
        out.append(1 if running >= k else 0)
    return out


def detect_people(det_model: YOLO, frame_bgr: np.ndarray, conf_thres: float) -> List[Tuple[int, int, int, int, float]]:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    pred = det_model.predict(frame_rgb, conf=conf_thres, verbose=False)
    if not pred:
        return []

    res = pred[0]

    # When there are no detections, res.boxes can be None
    if getattr(res, "boxes", None) is None or len(res.boxes) == 0:
        return []

    boxes = []
    for b in res.boxes:
        cls = int(b.cls.item())
        if cls != 0:  # COCO person
            continue
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        conf = float(b.conf.item())
        boxes.append((x1, y1, x2, y2, conf))
    return boxes


def classify_crops(cls_model: YOLO, crops_bgr: List[np.ndarray]) -> np.ndarray:
    """
    Returns probability of class 'tag' for each crop.
    Assumes the classifier was trained with folders: tag/ and no_tag/
    """
    if not crops_bgr:
        return np.zeros((0,), dtype=np.float32)

    # Ultralytics can take numpy images directly
    results = cls_model.predict(crops_bgr, verbose=False)
    if not results:
        return np.zeros((len(crops_bgr),), dtype=np.float32)
    # Find index of class name 'tag'
    names = results[0].names  # dict: idx -> name
    tag_idx = None
    for k, v in names.items():
        if v == "tag":
            tag_idx = k
            break
    if tag_idx is None:
        raise RuntimeError("Classifier does not have a class named 'tag'. Check your training folders.")

    probs = []
    for r in results:
        probs.append(float(r.probs.data[tag_idx].item()))
    return np.array(probs, dtype=np.float32)


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to input video")
    ap.add_argument("--out", required=True, help="Output folder")
    ap.add_argument("--det-weights", default="weights/person_det.pt", help="Person detector weights")
    ap.add_argument("--cls-weights", default="weights/tag_cls_best.pt", help="Tag classifier weights")
    ap.add_argument("--stride", type=int, default=1, help="Process every Nth frame")
    ap.add_argument("--det-conf", type=float, default=0.15, help="Detector confidence threshold")
    ap.add_argument("--cls-thr", type=float, default=0.20, help="Classifier threshold for tag")
    ap.add_argument("--crop-upscale", type=float, default=2.0, help="Upscale crop before classification")
    ap.add_argument("--smooth-window", type=int, default=5, help="Smoothing window in frames")
    ap.add_argument("--smooth-k", type=int, default=2, help="Positives needed in window")
    ap.add_argument("--save-annotated", action="store_true", help="Write annotated mp4")
    ap.add_argument("--debug-crops", action="store_true", help="Save top crops per frame to out/crops_debug")
    args = ap.parse_args()

    out_dir = args.out
    ensure_dir(out_dir)
    crops_debug_dir = os.path.join(out_dir, "crops_debug")
    if args.debug_crops:
        ensure_dir(crops_debug_dir)

    # Presets: keep both, but you can later choose only one if it performs better
    presets = [
        CropPreset("chest", 0.10, 0.70, 0.05),
        CropPreset("lower", 0.45, 0.98, 0.05),
    ]

    det_model = YOLO(args.det_weights)
    cls_model = YOLO(args.cls_weights)
    print("det task:", det_model.task, "det names sample:", list(det_model.names.items())[:3])
    print("cls task:", cls_model.task, "cls names:", cls_model.names)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Optional annotated video writer
    writer = None
    if args.save_annotated:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_vid = os.path.join(out_dir, "annotated.mp4")
        writer = cv2.VideoWriter(out_vid, fourcc, fps / args.stride, (W, H))

    crop_rows = []
    frame_rows = []

    frame_idx = 0
    processed_frames = 0
    raw_frame_preds = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % args.stride != 0:
            frame_idx += 1
            continue

        time_sec = frame_idx / fps

        people = detect_people(det_model, frame, args.det_conf)

        # Build crops for classification and keep metadata aligned
        crops = []
        crop_meta = []  # frame_idx, person_idx, preset, det_conf, person_box, crop_box
        for pi, (x1, y1, x2, y2, det_conf) in enumerate(people):
            for preset in presets:
                cb = crop_from_box(x1, y1, x2, y2, W, H, preset.y1, preset.y2, preset.xpad)
                if cb is None:
                    continue
                cx1, cy1, cx2, cy2 = cb
                crop = frame[cy1:cy2, cx1:cx2]
                if crop.size == 0:
                    continue
                if args.crop_upscale and args.crop_upscale != 1.0:
                    crop = cv2.resize(
                        crop,
                        None,
                        fx=args.crop_upscale,
                        fy=args.crop_upscale,
                        interpolation=cv2.INTER_CUBIC,
                    )
                crops.append(crop)
                crop_meta.append((pi, preset.name, det_conf, (x1, y1, x2, y2), (cx1, cy1, cx2, cy2)))

        if len(crops) > 0:
            p_tag = classify_crops(cls_model, crops)
        else:
            p_tag = np.zeros((0,), dtype=np.float32)

        # Aggregate to frame prediction: any crop above threshold
        staff_present_raw = int((p_tag >= args.cls_thr).any()) if len(p_tag) else 0
        raw_frame_preds.append(staff_present_raw)

        # Choose staff coords: take the crop with highest p_tag above threshold (or overall max)
        staff_x = ""
        staff_y = ""
        staff_count = 0

        best_i = None
        if len(p_tag) > 0:
            best_i = int(np.argmax(p_tag))
            if p_tag[best_i] >= args.cls_thr:
                # Count crops above threshold, rough proxy
                staff_count = int((p_tag >= args.cls_thr).sum())

                pi, preset_name, det_conf, pbox, cbox = crop_meta[best_i]
                x1, y1, x2, y2 = pbox
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                staff_x = f"{cx:.1f}"
                staff_y = f"{cy:.1f}"

        # Save per-crop rows
        for i, (pi, preset_name, det_conf, pbox, cbox) in enumerate(crop_meta):
            crop_rows.append({
                "frame_idx": frame_idx,
                "time_sec": f"{time_sec:.3f}",
                "person_idx": pi,
                "preset": preset_name,
                "det_conf": f"{det_conf:.4f}",
                "tag_prob": f"{float(p_tag[i]) if len(p_tag) else 0.0:.6f}",
                "is_tag": int(float(p_tag[i]) >= args.cls_thr) if len(p_tag) else 0,
                "person_x1": pbox[0], "person_y1": pbox[1], "person_x2": pbox[2], "person_y2": pbox[3],
                "crop_x1": cbox[0], "crop_y1": cbox[1], "crop_x2": cbox[2], "crop_y2": cbox[3],
            })

        # Optional crop debug saving: save top 2 crops per frame
        if args.debug_crops and len(p_tag) > 0:
            top_idx = np.argsort(-p_tag)[:2]
            for rank, i in enumerate(top_idx):
                cv2.imwrite(
                    os.path.join(crops_debug_dir, f"f{frame_idx:06d}_rank{rank}_p{float(p_tag[i]):.3f}.jpg"),
                    crops[i]
                )

        # Annotate frame
        if writer is not None:
            vis = frame.copy()
            for (x1, y1, x2, y2, det_conf) in people:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if best_i is not None:
                pi, preset_name, det_conf, pbox, _ = crop_meta[best_i]
                x1, y1, x2, y2 = pbox
                txt = f"best tag prob={float(p_tag[best_i]):.2f}"
                cv2.putText(vis, txt, (x1, max(0, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            writer.write(vis)

        frame_rows.append({
            "frame_idx": frame_idx,
            "time_sec": f"{time_sec:.3f}",
            "staff_present_raw": staff_present_raw,
            "staff_count": staff_count,
            "staff_x": staff_x,
            "staff_y": staff_y,
        })

        processed_frames += 1
        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    # Smoothing at end
    smooth = smooth_binary(raw_frame_preds, args.smooth_window, args.smooth_k)
    for i, s in enumerate(smooth):
        frame_rows[i]["staff_present_smooth"] = s

    # Write CSVs
    crop_csv = os.path.join(out_dir, "predictions_crop.csv")
    frame_csv = os.path.join(out_dir, "predictions_frame.csv")

    if crop_rows:
        with open(crop_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(crop_rows[0].keys()))
            w.writeheader()
            w.writerows(crop_rows)

    if frame_rows:
        with open(frame_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()))
            w.writeheader()
            w.writerows(frame_rows)

    print("Done.")
    print("Frames processed:", processed_frames)
    print("Wrote:", frame_csv)
    if crop_rows:
        print("Wrote:", crop_csv)
    if args.save_annotated:
        print("Wrote:", os.path.join(out_dir, "annotated.mp4"))


if __name__ == "__main__":
    main()
