#!/usr/bin/env python3
"""
RoadSafe AI - Batch Number Plate Detection + OCR

Reads frames recursively from Data/extracted_frames_all.
Writes crops, annotated frames, and a CSV report to
Data/plate_detection_all. Source videos and extracted frames are not modified.
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

try:
    import easyocr
except ImportError:
    easyocr = None

try:
    import torch
except ImportError:
    torch = None


def get_device():
    if torch is not None:
        try:
            if torch.backends.mps.is_available():
                return "mps"
        except (AttributeError, RuntimeError):
            pass
        if torch.cuda.is_available():
            return "0"
    return "cpu"


def read_plate_text(reader, crop):
    if reader is None or crop is None or crop.size == 0:
        return "OCR Disabled"

    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        enlarged = cv2.resize(
            gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC
        )
        # detail=1 gives text, confidence and coordinates.
        results = reader.readtext(enlarged, detail=1, paragraph=False)
        parts = [
            str(item[1]).strip()
            for item in results
            if len(item) > 1 and str(item[1]).strip()
        ]
        return " ".join(parts) if parts else "Text Not Read"
    except Exception as exc:
        print(f"  OCR warning: {exc}")
        return "Text Not Read"


def main():
    parser = argparse.ArgumentParser(
        description="Detect number plates in all RoadSafe AI extracted frames."
    )
    parser.add_argument("--input", default="Data/extracted_frames_all")
    parser.add_argument("--output", default="Data/plate_detection_all")
    parser.add_argument("--model", default="models/license_plate_detector.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument(
        "--no-ocr", action="store_true",
        help="Only detect/crop plates; skip EasyOCR."
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    input_root = (project_root / args.input).resolve()
    output_root = (project_root / args.output).resolve()
    model_path = (project_root / args.model).resolve()

    if not input_root.is_dir():
        raise SystemExit(f"ERROR: Input folder not found: {input_root}")
    if not model_path.is_file():
        raise SystemExit(f"ERROR: YOLO plate model not found: {model_path}")
    if not 0 < args.conf < 1:
        raise SystemExit("ERROR: --conf must be between 0 and 1.")

    frame_paths = sorted(
        p for p in input_root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not frame_paths:
        raise SystemExit(f"ERROR: No image frames found in {input_root}")

    if not args.no_ocr and easyocr is None:
        raise SystemExit(
            "ERROR: EasyOCR is not installed. Run `pip install easyocr`, "
            "or use --no-ocr for detection-only."
        )

    # Avoid mixing a new run with old outputs.
    if output_root.exists() and any(output_root.iterdir()):
        raise SystemExit(
            f"ERROR: Output folder is not empty: {output_root}\n"
            "Rename/archive it or choose a new --output folder. "
            "No existing output was overwritten."
        )

    print("=" * 60)
    print("ROADSAFE AI - BATCH NUMBER PLATE DETECTION")
    print("=" * 60)
    print(f"Frames found : {len(frame_paths)}")
    print(f"Input        : {input_root}")
    print(f"Output       : {output_root}")
    print(f"YOLO model   : {model_path}")
    print(f"Confidence   : {args.conf}")
    print(f"OCR          : {'OFF' if args.no_ocr else 'ON'}")

    device = get_device()
    print(f"Device       : {device}")
    print("Loading YOLO model...")
    model = YOLO(str(model_path))

    reader = None
    if not args.no_ocr:
        print("Loading EasyOCR (English)...")
        reader = easyocr.Reader(["en"], gpu=(device == "0"))

    crops_root = output_root / "cropped_plates"
    annotated_root = output_root / "detected_frames"
    crops_root.mkdir(parents=True, exist_ok=True)
    annotated_root.mkdir(parents=True, exist_ok=True)

    report_path = output_root / "number_plate_report.csv"
    scanned = 0
    frames_with_plates = 0
    plates_found = 0
    unreadable_frames = 0
    started = time.time()

    with report_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        columns = [
            "video_folder", "frame_file", "plate_index",
            "yolo_confidence", "recognized_text", "crop_path",
            "annotated_frame_path",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()

        for index, frame_path in enumerate(frame_paths, start=1):
            rel = frame_path.relative_to(input_root)
            video_folder = rel.parent
            frame = cv2.imread(str(frame_path))
            scanned += 1

            if frame is None:
                unreadable_frames += 1
                print(f"[{index}/{len(frame_paths)}] Cannot read: {rel}")
                continue

            prediction = model.predict(
                source=frame,
                conf=args.conf,
                verbose=False,
                device=device,
            )[0]

            annotated = frame.copy()
            this_frame_count = 0
            crop_dir = crops_root / video_folder
            annotated_dir = annotated_root / video_folder
            annotated_path = annotated_dir / f"{frame_path.stem}_detected.jpg"

            for plate_index, box in enumerate(prediction.boxes):
                x1, y1, x2, y2 = [
                    int(v) for v in box.xyxy[0].tolist()
                ]
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                crop_dir.mkdir(parents=True, exist_ok=True)
                annotated_dir.mkdir(parents=True, exist_ok=True)

                crop_path = crop_dir / (
                    f"{frame_path.stem}_plate_{plate_index:02d}.jpg"
                )
                if not cv2.imwrite(str(crop_path), crop):
                    print(f"WARNING: Failed to save crop: {crop_path}")
                    continue

                confidence = float(box.conf[0].item())
                text = read_plate_text(reader, crop)

                cv2.rectangle(
                    annotated, (x1, y1), (x2, y2), (0, 255, 0), 2
                )
                cv2.putText(
                    annotated,
                    f"{text[:28]} [{confidence:.2f}]",
                    (x1, max(22, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )

                writer.writerow({
                    "video_folder": str(video_folder),
                    "frame_file": frame_path.name,
                    "plate_index": plate_index + 1,
                    "yolo_confidence": f"{confidence:.4f}",
                    "recognized_text": text,
                    "crop_path": str(crop_path.relative_to(project_root)),
                    "annotated_frame_path": str(
                        annotated_path.relative_to(project_root)
                    ),
                })
                plates_found += 1
                this_frame_count += 1

            if this_frame_count:
                cv2.imwrite(str(annotated_path), annotated)
                frames_with_plates += 1

            if index % 100 == 0 or index == len(frame_paths):
                csv_file.flush()
                elapsed = (time.time() - started) / 60
                print(
                    f"Progress: {index}/{len(frame_paths)} "
                    f"({index / len(frame_paths) * 100:.1f}%) | "
                    f"plates: {plates_found} | elapsed: {elapsed:.1f} min"
                )

    elapsed = (time.time() - started) / 60
    print("\n" + "=" * 60)
    print("BATCH DETECTION FINISHED")
    print("=" * 60)
    print(f"Frames scanned          : {scanned}")
    print(f"Frames with plates      : {frames_with_plates}")
    print(f"Total plates detected   : {plates_found}")
    print(f"Unreadable input frames : {unreadable_frames}")
    print(f"Processing time         : {elapsed:.2f} minutes")
    print(f"CSV report              : {report_path}")
    print(f"Cropped plates          : {crops_root}")
    print(f"Annotated frames        : {annotated_root}")
    print("Input frames and videos were not modified.")


if __name__ == "__main__":
    main()
