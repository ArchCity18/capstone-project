"""
download_models.py
Downloads the two pretrained OpenCV DNN models needed by this project:

  1. deploy.prototxt + res10_300x300_ssd_iter_140000.caffemodel
     -> the face DETECTOR (OpenCV's standard SSD/ResNet-10 Caffe model)

  2. openface_nn4.small2.v1.t7
     -> the face EMBEDDER (OpenFace, produces a 128-d vector per face)

Run this once before build_embeddings.py:
    python src/download_models.py
"""

import os
import urllib.request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

FILES = {
    "deploy.prototxt": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel": "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
    "openface_nn4.small2.v1.t7": "https://raw.githubusercontent.com/egcode/face-recognition-opencv/master/openface_nn4.small2.v1.t7",
}


def download(filename, url):
    dest = os.path.join(MODELS_DIR, filename)
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        print(f"[SKIP] {filename} already present ({os.path.getsize(dest)} bytes)")
        return
    print(f"[DOWNLOAD] {filename} <- {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"[OK] saved {os.path.getsize(dest)} bytes -> {dest}")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    for filename, url in FILES.items():
        try:
            download(filename, url)
        except Exception as e:
            print(f"[FAIL] Could not download {filename}: {e}")
            print("       Download it manually and place it in the models/ folder.")


if __name__ == "__main__":
    main()
