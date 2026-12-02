
import os
import csv
import easyocr
import cv2
from pathlib import Path

# Project paths
INPUT_DIR = Path("Data/enhanced_plates_master")
OUTPUT_DIR = Path("Data/ocr_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILE = OUTPUT_DIR / "plate_ocr_results.csv"

print("Loading EasyOCR...")
reader = easyocr.Reader(['en'], gpu=False)

image_extensions = {".jpg", ".jpeg", ".png", ".webp"}

images = [
    p for p in INPUT_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in image_extensions
]

print(f"Total images found: {len(images)}")

with open(CSV_FILE, "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)
    writer.writerow(["Image", "Detected Text", "Confidence", "Status"])

    for index, image_path in enumerate(images, start=1):
        try:
            image = cv2.imread(str(image_path))

            if image is None:
                writer.writerow([str(image_path), "", "", "Image Error"])
                continue

            results = reader.readtext(
                image,
                detail=1,
                paragraph=False
            )

            detected_text = " | ".join(
                item[1] for item in results
            )

            confidence = (
                round(sum(item[2] for item in results) / len(results), 3)
                if results else 0
            )

            status = "Detected" if results else "No Text"

            writer.writerow([
                str(image_path),
                detected_text,
                confidence,
                status
            ])

            print(
                f"[{index}/{len(images)}] "
                f"{image_path.name} -> {detected_text}"
            )

        except Exception as error:
            writer.writerow([
                str(image_path), "", "", f"Error: {error}"
            ])
            print(f"Error: {image_path.name}: {error}")

print("\nOCR TEST COMPLETED")
print(f"CSV saved: {CSV_FILE}")
