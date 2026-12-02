
import cv2
import easyocr
import os
import csv
import re
import time
import numpy as np
from pathlib import Path

# ==========================================
# ROADSAFE AI - NUMBER PLATE ENHANCEMENT
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

# Change this path to your actual input folder
INPUT_DIR = BASE_DIR / "Data" / "number_plates"

OUTPUT_DIR = BASE_DIR / "Data" / "enhanced_plates"
RESULT_DIR = BASE_DIR / "Data" / "plate_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILE = RESULT_DIR / "plate_results.csv"

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Process limit: 500 or 1000
MAX_IMAGES = 500

# ==========================================
# EASY OCR INITIALIZATION
# ==========================================

print("\nInitializing EasyOCR...")

reader = easyocr.Reader(
    ["en"],
    gpu=False,
    verbose=False
)

print("EasyOCR initialized successfully!")

# ==========================================
# IMAGE ENHANCEMENT
# ==========================================

def enhance_image(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Noise reduction
    denoised = cv2.bilateralFilter(
        gray, 9, 75, 75
    )

    # Improve contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    contrast = clahe.apply(denoised)

    # Sharpen image
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    sharpened = cv2.filter2D(
        contrast,
        -1,
        kernel
    )

    return sharpened


# ==========================================
# PLATE TEXT VALIDATION
# ==========================================

def clean_text(text):

    text = text.upper()
    text = re.sub(r"[^A-Z0-9]", "", text)

    return text


# ==========================================
# LOAD IMAGES
# ==========================================

if not INPUT_DIR.exists():

    print("\nERROR: Input folder not found!")
    print("Expected folder:", INPUT_DIR)
    print("Please update INPUT_DIR.")
    raise SystemExit(1)

images = sorted([
    file for file in INPUT_DIR.iterdir()
    if file.is_file()
    and file.suffix.lower() in SUPPORTED_FORMATS
])

images = images[:MAX_IMAGES]

print("\n================================")
print("ROADSAFE AI - PLATE PROCESSING")
print("================================")

print("Images found:", len(images))
print("Processing limit:", MAX_IMAGES)

if not images:
    print("No images found.")
    raise SystemExit(0)


# ==========================================
# CSV INITIALIZATION / RESUME
# ==========================================

processed = set()

if CSV_FILE.exists():

    with open(CSV_FILE, "r", newline="", encoding="utf-8") as f:

        for row in csv.DictReader(f):
            processed.add(row["filename"])

new_file = not CSV_FILE.exists()

csv_file = open(
    CSV_FILE,
    "a",
    newline="",
    encoding="utf-8"
)

writer = csv.writer(csv_file)

if new_file:

    writer.writerow([
        "filename",
        "detected_text",
        "confidence",
        "status"
    ])


# ==========================================
# MAIN PROCESSING LOOP
# ==========================================

success = 0
failed = 0
skipped = 0

start_time = time.time()

try:

    for index, image_path in enumerate(images, 1):

        filename = image_path.name

        if filename in processed:
            skipped += 1
            continue

        print(
            f"\n[{index}/{len(images)}] Processing: {filename}"
        )

        image = cv2.imread(str(image_path))

        if image is None:

            print("Invalid image!")

            writer.writerow([
                filename,
                "",
                "",
                "Invalid image"
            ])

            failed += 1
            csv_file.flush()
            continue

        try:

            sharpened = enhance_image(image)

            # Save enhanced image
            output_path = OUTPUT_DIR / filename

            cv2.imwrite(
                str(output_path),
                sharpened
            )

            # OCR Detection
            ocr_results = reader.readtext(
                sharpened,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                detail=1,
                paragraph=False,
                batch_size=1
            )

            detected = []

            for result in ocr_results:

                text = clean_text(result[1])
                confidence = float(result[2])

                if text and confidence >= 0.30:

                    detected.append(
                        (text, confidence)
                    )

            if detected:

                best_text, best_confidence = max(
                    detected,
                    key=lambda item: item[1]
                )

                status = "Detected"

                print(
                    f"Plate: {best_text} | "
                    f"Confidence: {best_confidence:.2%}"
                )

                success += 1

                writer.writerow([
                    filename,
                    best_text,
                    f"{best_confidence:.4f}",
                    status
                ])

            else:

                print("No plate text detected.")

                writer.writerow([
                    filename,
                    "",
                    "",
                    "No text detected"
                ])

                failed += 1

        except Exception as error:

            print("Processing error:", error)

            writer.writerow([
                filename,
                "",
                "",
                f"Error: {str(error)}"
            ])

            failed += 1

        # Save progress regularly
        csv_file.flush()

        elapsed = time.time() - start_time

        print(
            f"Progress: {index}/{len(images)} | "
            f"Elapsed: {elapsed:.1f}s"
        )

except KeyboardInterrupt:

    print("\nProcessing interrupted by user.")
    print("Saved results will be preserved.")

finally:

    csv_file.close()


# ==========================================
# FINAL REPORT
# ==========================================

total_time = time.time() - start_time

print("\n================================")
print("ROADSAFE AI - PROCESSING REPORT")
print("================================")

print("Total images:", len(images))
print("Successfully detected:", success)
print("Failed / no detection:", failed)
print("Skipped previously processed:", skipped)

print(f"Total time: {total_time:.2f} seconds")

print("\nEnhanced images:", OUTPUT_DIR)
print("CSV results:", CSV_FILE)

print("\nProcessing completed.")
