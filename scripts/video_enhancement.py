import os
import argparse
import time
import cv2


SUPPORTED_VIDEO = (".mp4", ".avi", ".mov", ".mkv", ".webm")


class RoadSafeVideoEnhancement:
    def __init__(self, output_dir="Data/enhanced_videos"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def reduce_noise(self, frame):
        return cv2.fastNlMeansDenoisingColored(
            frame, None, 5, 5, 7, 21
        )

    def enhance_contrast(self, frame):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )
        enhanced_l = clahe.apply(l_channel)

        merged = cv2.merge((enhanced_l, a_channel, b_channel))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def sharpen_frame(self, frame):
        blurred = cv2.GaussianBlur(frame, (0, 0), 1.0)
        return cv2.addWeighted(frame, 1.3, blurred, -0.3, 0)

    def enhance_frame(self, frame):
        frame = self.reduce_noise(frame)
        frame = self.enhance_contrast(frame)
        return self.sharpen_frame(frame)

    def process_video(self, video_path):
        if not os.path.isfile(video_path):
            print(f"[SKIP] File not found: {video_path}")
            return {"file": video_path, "status": "missing",
                    "frames": 0, "output": ""}

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video: {video_path}")
            return {"file": video_path, "status": "open_failed",
                    "frames": 0, "output": ""}

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or width <= 0 or height <= 0:
            cap.release()
            print(f"[ERROR] Invalid video properties: {video_path}")
            return {"file": video_path, "status": "invalid_video",
                    "frames": 0, "output": ""}

        stem = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(
            self.output_dir, stem + "_enhanced.mp4"
        )

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            print(f"[ERROR] Cannot create output: {output_path}")
            return {"file": video_path, "status": "writer_failed",
                    "frames": 0, "output": ""}

        processed = 0
        started = time.time()
        print(f"\n[START] {os.path.basename(video_path)}")
        print(f"        Resolution: {width}x{height} | FPS: {fps:.2f}"
              f" | Frames: {total_frames}")

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                enhanced = self.enhance_frame(frame)
                writer.write(enhanced)
                processed += 1

                if processed % 100 == 0:
                    percent = (
                        processed / total_frames * 100
                        if total_frames > 0 else 0
                    )
                    print(
                        f"        Progress: {processed}/{total_frames} "
                        f"({percent:.1f}%)"
                    )
        except Exception as exc:
            print(f"[ERROR] Processing failed for {video_path}: {exc}")
            return {"file": video_path, "status": "processing_failed",
                    "frames": processed, "output": ""}
        finally:
            cap.release()
            writer.release()

        elapsed = time.time() - started
        if processed == 0:
            if os.path.exists(output_path):
                os.remove(output_path)
            print(f"[ERROR] No frames were processed: {video_path}")
            return {"file": video_path, "status": "empty",
                    "frames": 0, "output": ""}

        print(f"[DONE] {os.path.basename(video_path)}")
        print(f"       Frames: {processed} | Time: {elapsed:.1f}s")
        print(f"       Output: {output_path}")

        return {"file": video_path, "status": "success",
                "frames": processed, "output": output_path}

    def process_all(self, input_dir="Data/raw_videos"):
        if not os.path.isdir(input_dir):
            print(f"[ERROR] Input folder not found: {input_dir}")
            print("Run this script from your RoadSafe AI project root.")
            return []

        videos = sorted(
            os.path.join(input_dir, name)
            for name in os.listdir(input_dir)
            if name.lower().endswith(SUPPORTED_VIDEO)
            and os.path.isfile(os.path.join(input_dir, name))
        )

        if not videos:
            print(f"[INFO] No supported video files found in: {input_dir}")
            return []

        print("\n==========================================")
        print(" ROADSAFE AI - BATCH VIDEO ENHANCEMENT")
        print("==========================================")
        print(f"Input folder : {input_dir}")
        print(f"Output folder: {self.output_dir}")
        print(f"Videos found : {len(videos)}")
        print("Original videos will not be modified.")

        results = []
        for index, video_path in enumerate(videos, start=1):
            print(f"\n========== VIDEO {index}/{len(videos)} ==========")
            results.append(self.process_video(video_path))

        successful = [r for r in results if r["status"] == "success"]
        failed = [r for r in results if r["status"] != "success"]
        total_frames = sum(r["frames"] for r in successful)

        print("\n==========================================")
        print(" BATCH ENHANCEMENT SUMMARY")
        print("==========================================")
        print(f"Videos found      : {len(videos)}")
        print(f"Successfully done : {len(successful)}")
        print(f"Skipped/failed    : {len(failed)}")
        print(f"Total frames      : {total_frames}")
        print(f"Output folder     : {self.output_dir}")

        if failed:
            print("\nFiles needing attention:")
            for item in failed:
                print(f"- {item['file']} [{item['status']}]")

        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Enhance every supported video in Data/raw_videos."
    )
    parser.add_argument(
        "--input-dir",
        default="Data/raw_videos",
        help="Folder containing source videos (default: Data/raw_videos)"
    )
    parser.add_argument(
        "--output-dir",
        default="Data/enhanced_videos",
        help="Folder for enhanced videos (default: Data/enhanced_videos)"
    )
    args = parser.parse_args()

    enhancer = RoadSafeVideoEnhancement(output_dir=args.output_dir)
    enhancer.process_all(input_dir=args.input_dir)
