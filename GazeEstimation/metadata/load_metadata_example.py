import argparse
import os
import zipfile
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Inspect GazeCapture 2024 metadata (.npz or .zip)")
    parser.add_argument("--zip_path", type=str, default="gazecapture_2024_metadata.zip")
    parser.add_argument("--gazecapture_root", type=str, default="/path/to/GazeCapture")
    args = parser.parse_args()

    with zipfile.ZipFile(args.zip_path, "r") as zf:
        for split, fname in [("train", "gazecapture_2024_train_meta.npz"), ("test", "gazecapture_2024_test_meta.npz")]:
            with zf.open(fname) as f:
                data = np.load(f)
                n = len(data["subject"])
                subj = f"{int(data['subject'][0]):05d}"
                frame = f"{int(data['frame_idx'][0]):05d}.jpg"
                img_path = os.path.join(args.gazecapture_root, subj, "frames", frame)
                yf1, yf2, xf1, xf2 = [int(v) for v in data["face_box"][0]]
                yl1, yl2, xl1, xl2 = [int(v) for v in data["left_eye_box"][0]]
                yr1, yr2, xr1, xr2 = [int(v) for v in data["right_eye_box"][0]]
                rects_px = [
                    xf2 - xf1, yf2 - yf1, xf1, yf1,
                    xl2 - xl1, yl2 - yl1, xl1, yl1,
                    xr2 - xr1, yr2 - yr1, xr1, yr1,
                ]
                print(f"[{split}] N={n:,} | sample[0]: img={img_path}")
                print(f"  face_box={data['face_box'][0].tolist()}, rects_px={rects_px}, label={data['label_xy_cam'][0].tolist()}")


if __name__ == "__main__":
    main()
