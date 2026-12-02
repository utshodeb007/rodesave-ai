
import os
import cv2
import argparse
from pathlib import Path
from datetime import datetime

# =====================================================
# ROADSAFE AI - BATCH FRAME EXTRACTION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "Data" / "enhanced_videos"

OUTPUT_DIR = BASE_DIR / "Data" / "extracted_frames_all"

EXPECTED_VIDEOS = 505

SUPPORTED_FORMATS = (
    ".mp4", ".avi", ".mov", ".mkv", ".webm"
)


def get_videos():

    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(
            f"Input folder not found: {INPUT_DIR}"
        )

    videos = sorted(
        [
            path for path in INPUT_DIR.iterdir()
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_FORMATS
        ],
        key=lambda path: path.name.lower()
    )

    return videos


def dry_run(videos):

    print("\n====================================")
    print(" ROADSAFE AI - BATCH FRAME EXTRACTION")
    print("====================================")

    print("Input Folder:", INPUT_DIR)
    print("Output Folder:", OUTPUT_DIR)

    print("\nVideos Found:", len(videos))
    print("Expected Videos:", EXPECTED_VIDEOS)

    if len(videos) != EXPECTED_VIDEOS:
        print("\nERROR: Video count mismatch!")
        print("No processing started.")
        return False

    print("\nFirst 10 Videos:")

    for video in videos[:10]:
        print(" -", video.name)

    print("\n====================================")
    print("DRY RUN COMPLETED")
    print("No videos were processed.")
    print("Original and Enhanced Videos unchanged.")
    print("====================================")

    print("\nRun with --run to start extraction.")

    return True


def extract_video(video_path):

    video_name = video_path.stem

    save_dir = OUTPUT_DIR / video_name

    # Never overwrite an existing output folder.
    if save_dir.exists():

        marker = save_dir / "_COMPLETED.txt"

        if marker.is_file():
            print("\nAlready completed. Skipping:", video_name)
            return "skipped"

        raise RuntimeError(
            f"Output folder already exists but is incomplete: {save_dir}. "
            "Rename or inspect it before restarting."
        )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        print("\nERROR: Cannot open:", video_path.name)
        return "failed"

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    fps = cap.get(cv2.CAP_PROP_FPS)

    save_dir.mkdir(parents=True, exist_ok=False)

    frame_count = 0

    print("\n------------------------------------")
    print("Processing:", video_path.name)
    print("Total Frames:", total_frames)
    print("FPS:", fps)
    print("------------------------------------")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_name = (
                f"frame_{frame_count:06d}.jpg"
            )

            frame_path = save_dir / frame_name

            success = cv2.imwrite(
                str(frame_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 95]
            )

            if not success:
                raise RuntimeError(
                    f"Failed to save frame: {frame_path}"
                )

            frame_count += 1

            if frame_count % 100 == 0:

                print(
                    f"Frames: {frame_count}/{total_frames}"
                )

        # Detect incomplete or unreadable video.
        if frame_count == 0:
            raise RuntimeError("No frames extracted.")

        if total_frames > 0 and frame_count != total_frames:
            raise RuntimeError(
                f"Frame mismatch: expected {total_frames}, "
                f"read {frame_count}"
            )

        marker = save_dir / "_COMPLETED.txt"

        marker.write_text(
            f"Video: {video_path.name}\n"
            f"Extracted Frames: {frame_count}\n"
            f"Completed: {datetime.now().isoformat()}\n",
            encoding="utf-8"
        )

        print("Completed:", video_name)
        print("Extracted Frames:", frame_count)

        return "success"

    finally:
        cap.release()


def run_batch(videos):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    success_count = 0
    skipped_count = 0
    failed_count = 0

    total = len(videos)

    print("\n====================================")
    print(" ROADSAFE AI - EXTRACTION STARTED")
    print(" Total Videos:", total)
    print("====================================")

    for index, video in enumerate(videos, start=1):

        print(
            f"\nVIDEO {index}/{total}"
        )

        try:

            result = extract_video(video)

            if result == "success":
                success_count += 1

            elif result == "skipped":
                skipped_count += 1

            else:
                failed_count += 1

        except Exception as error:

            failed_count += 1

            print("ERROR:", error)
            print("Batch stopped for safety.")

            break

    print("\n====================================")
    print(" BATCH EXTRACTION REPORT")
    print("====================================")

    print("Total Videos:", total)
    print("Successfully Processed:", success_count)
    print("Already Completed:", skipped_count)
    print("Failed:", failed_count)

    print("\nOutput Location:", OUTPUT_DIR)

    print("\nROADSAFE AI - BATCH FINISHED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="RoadSafe AI Batch Frame Extraction"
    )

    parser.add_argument(
        "--run",
        action="store_true",
        help="Start actual frame extraction"
    )

    args = parser.parse_args()

    videos = get_videos()

    if not dry_run(videos):
        raise SystemExit(1)

    if args.run:

        print("\nStarting all 505 videos...")

        run_batch(videos)

    else:

        print("\nSAFE MODE: No processing performed.")
