
import cv2
import os
import argparse


class RoadSafeFrameExtractor:

    def __init__(self, output_dir="Data/extracted_frames"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def extract_frames(self, video_path):

        if not os.path.isfile(video_path):
            print("ERROR: Video file not found!")
            return

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print("ERROR: Cannot open video!")
            return

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = cap.get(cv2.CAP_PROP_FPS)

        video_name = os.path.splitext(
            os.path.basename(video_path)
        )[0]

        save_dir = os.path.join(
            self.output_dir,
            video_name
        )

        os.makedirs(save_dir, exist_ok=True)

        frame_count = 0

        print("\nROADSAFE AI - FRAME EXTRACTION")
        print("--------------------------------")
        print("Input Video:", video_path)
        print("FPS:", fps)
        print("Total Frames:", total_frames)
        print("\nExtraction Started...\n")

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_name = f"frame_{frame_count:05d}.jpg"

            frame_path = os.path.join(
                save_dir,
                frame_name
            )

            success = cv2.imwrite(
                frame_path,
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 95]
            )

            if not success:
                print("Failed:", frame_path)
                break

            frame_count += 1

            if frame_count % 10 == 0:
                print(
                    f"Extracted: {frame_count}/{total_frames}"
                )

        cap.release()

        print("\n--------------------------------")
        print("FRAME EXTRACTION COMPLETED")
        print("--------------------------------")
        print("Extracted Frames:", frame_count)
        print("Saved Location:", save_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="RoadSafe AI Frame Extraction"
    )

    parser.add_argument(
        "--video",
        required=True,
        help="Enhanced video path"
    )

    args = parser.parse_args()

    extractor = RoadSafeFrameExtractor()

    extractor.extract_frames(args.video)
