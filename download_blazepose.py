"""
Download BlazePose models for OpenVINO.
These models provide real 3D world coordinates.
"""
import os
import urllib.request
import zipfile
from pathlib import Path

MODELS_DIR = Path("models")

# BlazePose models from geaxgx/openvino_blazepose
# Using Google Drive for the model archive
BLAZEPOSE_MODELS = {
    "pose_detection_FP32.xml": "https://raw.githubusercontent.com/geaxgx/openvino_blazepose/main/models/pose_detection_FP32.xml",
    "pose_detection_FP32.bin": "https://raw.githubusercontent.com/geaxgx/openvino_blazepose/main/models/pose_detection_FP32.bin",
    "pose_landmark_full_FP32.xml": "https://raw.githubusercontent.com/geaxgx/openvino_blazepose/main/models/pose_landmark_full_FP32.xml",
    "pose_landmark_full_FP32.bin": "https://raw.githubusercontent.com/geaxgx/openvino_blazepose/main/models/pose_landmark_full_FP32.bin",
    "pose_landmark_lite_FP32.xml": "https://raw.githubusercontent.com/geaxgx/openvino_blazepose/main/models/pose_landmark_lite_FP32.xml",
    "pose_landmark_lite_FP32.bin": "https://raw.githubusercontent.com/geaxgx/openvino_blazepose/main/models/pose_landmark_lite_FP32.bin",
}

def download_file(url: str, dest: Path) -> bool:
    """Download a file from URL to destination."""
    try:
        print(f"  Downloading {dest.name}...")
        urllib.request.urlretrieve(url, str(dest))
        return True
    except Exception as e:
        print(f"  [ERROR] Failed to download {dest.name}: {e}")
        return False

def main():
    print("=" * 50)
    print("BlazePose Model Downloader")
    print("=" * 50)
    
    # Create models directory
    MODELS_DIR.mkdir(exist_ok=True)
    
    print(f"\nDownloading BlazePose models to {MODELS_DIR}/")
    print("These models provide real 3D world coordinates.\n")
    
    success_count = 0
    for filename, url in BLAZEPOSE_MODELS.items():
        dest = MODELS_DIR / filename
        
        if dest.exists():
            print(f"  [SKIP] {filename} already exists")
            success_count += 1
            continue
        
        if download_file(url, dest):
            success_count += 1
    
    print(f"\nDownloaded {success_count}/{len(BLAZEPOSE_MODELS)} files")
    
    if success_count == len(BLAZEPOSE_MODELS):
        print("\n[SUCCESS] All BlazePose models downloaded!")
        print("\nModels available:")
        print("  - pose_detection: Detects person in frame")
        print("  - pose_landmark_lite: Fast, less accurate")
        print("  - pose_landmark_full: Balanced speed/accuracy")
        print("\nTo use with XMX cores, run with device='GPU'")
    else:
        print("\n[WARNING] Some models failed to download")
        print("Try manually downloading from:")
        print("  https://github.com/geaxgx/openvino_blazepose/tree/main/models")

if __name__ == "__main__":
    main()
