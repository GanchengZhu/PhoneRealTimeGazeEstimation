# GazeCapture Metadata (2024 MGazeNet Phone Split)

This directory provides the **metadata-only** archive (`gazecapture_2024_metadata.zip`, **no face images included**) used for reproducing the **MGazeNet** GazeCapture (Phone) training and evaluation pipeline in this repository.

> **Privacy & Dataset Access Notice / 隐私与数据集说明**
> - This archive contains **only bounding boxes, frame indices, face-grid coordinates, and gaze labels** — **zero raw or cropped face images are included**.
> - To obtain the raw GazeCapture images, please apply through the official *Eye Tracking for Everyone* dataset release ([arXiv:1606.05814](https://arxiv.org/abs/1606.05814)).

---

## 1. Archive Contents / 压缩包内容

`gazecapture_2024_metadata.zip` (LZMA-compressed `.zip`, ~12.6 MB) contains:

| File | Samples (`N`) | Description |
| --- | :---: | --- |
| `gazecapture_2024_train_meta.npz` | `1,062,489` | GazeCapture `train` split (`device="phone"`, `1,080` subjects) |
| `gazecapture_2024_test_meta.npz` | `141,421` | GazeCapture `test` split (`device="phone"`, `121` subjects) |
| `README_meta.txt` | — | Concise field summary inside the archive |

### Selection & Filtering Rules / 筛选规则

- **Subjects excluded**: `['01185', '02585', '01730', '02065']`
- **Device filter**: `"phone" in info["DeviceName"].lower()` (matches iPhone devices in GazeCapture)
- **Split filter**: `info["Dataset"] == "train"` / `"test"`
- **Validity checks**: `appleFace.json`, `appleLeftEye.json`, `appleRightEye.json`, and `faceGrid.json` all have `IsValid == 1`, with positive box widths/heights and non-negative top-left coordinates (`x >= 0`, `y >= 0`, `w > 0`, `h > 0`).

---

## 2. NPZ Schema / 字段格式说明

Each `.npz` file stores aligned NumPy arrays of length `N`:

| Key | Dtype | Shape | Description |
| --- | --- | --- | --- |
| `subject` | `int32` | `(N,)` | Subject ID integer; zero-pad to 5 digits (`f"{s:05d}"`) |
| `frame_idx` | `int32` | `(N,)` | Frame index; relative image path is `f"{s:05d}/frames/{idx:05d}.jpg"` |
| `face_box` | `int16` | `(N, 4)` | Face crop `[y1, y2, x1, x2]` in pixel coordinates |
| `left_eye_box` | `int16` | `(N, 4)` | Left eye crop `[y1, y2, x1, x2]` in pixel coordinates |
| `right_eye_box` | `int16` | `(N, 4)` | Right eye crop `[y1, y2, x1, x2]` in pixel coordinates |
| `grid_box` | `int16` | `(N, 4)` | 25×25 iTracker face-grid region `[y1, y2, x1, x2]` |
| `label_xy_cam` | `float32` | `(N, 2)` | Ground-truth gaze target `[XCam, YCam]` in **cm** |

### Reconstructing the 12-D `rects` Input for `MGazeNet`

Given `face_box = [yf1, yf2, xf1, xf2]`, `left_eye_box = [yl1, yl2, xl1, xl2]`, `right_eye_box = [yr1, yr2, xr1, xr2]`, and image size `(width, height)`:

```python
rects = np.array([
    xf2 - xf1, yf2 - yf1, xf1, yf1,
    xl2 - xl1, yl2 - yl1, xl1, yl1,
    xr2 - xr1, yr2 - yr1, xr1, yr1,
], dtype=np.float32) / np.array([width, height] * 6, dtype=np.float32)
```

---

## 3. Quick Usage / 使用示例

Run [load_metadata_example.py](load_metadata_example.py) directly against `gazecapture_2024_metadata.zip` (or unzip first):

```bash
python load_metadata_example.py --zip_path gazecapture_2024_metadata.zip --gazecapture_root /path/to/GazeCapture
```

Minimal Python snippet:

```python
import numpy as np

data = np.load("gazecapture_2024_test_meta.npz")
print("Total test samples:", len(data["subject"]))  # 141421

i = 0
subj = f"{int(data['subject'][i]):05d}"
frame = f"{int(data['frame_idx'][i]):05d}.jpg"
img_rel_path = f"{subj}/frames/{frame}"
face_box = data["face_box"][i]          # [y1, y2, x1, x2]
left_box = data["left_eye_box"][i]      # [y1, y2, x1, x2]
right_box = data["right_eye_box"][i]    # [y1, y2, x1, x2]
grid_box = data["grid_box"][i]          # [y1, y2, x1, x2]
label = data["label_xy_cam"][i]         # [XCam, YCam] (cm)
```
