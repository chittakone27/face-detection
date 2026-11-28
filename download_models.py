"""Download the pretrained ONNX models (YuNet detector + SFace recognizer)."""
import os
import urllib.request

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/"
MODELS = {
    "face_detection_yunet_2023mar.onnx": ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": ZOO + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(out_dir, exist_ok=True)
for name, url in MODELS.items():
    path = os.path.join(out_dir, name)
    if os.path.exists(path) and os.path.getsize(path) > 100_000:
        print("already present:", name)
        continue
    print("downloading", name, "...")
    urllib.request.urlretrieve(url, path)
    print("  saved", path, os.path.getsize(path), "bytes")
