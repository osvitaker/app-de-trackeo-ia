"""
Download MoveNet SinglePose Thunder FP16 model for OpenVINO.
"""
import urllib.request
import zipfile
import os
from pathlib import Path

def download_movenet_fp16():
    """Download MoveNet Thunder FP16 TFLite model."""
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(exist_ok=True)
    
    # MoveNet Thunder FP16 (float16 quantization - better accuracy)
    url = "https://tfhub.dev/google/lite-model/movenet/singlepose/thunder/tflite/float16/4?lite-format=tflite"
    tflite_path = models_dir / "movenet_thunder_f16.tflite"
    
    print(f"[INFO] Downloading MoveNet Thunder FP16...")
    
    try:
        urllib.request.urlretrieve(url, tflite_path)
        print(f"[INFO] Downloaded: {tflite_path}")
        return tflite_path
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        return None

def convert_to_openvino(tflite_path: Path):
    """Convert to OpenVINO IR."""
    import openvino as ov
    from openvino import save_model
    
    output_path = tflite_path.parent / "movenet_thunder_fp16.xml"
    
    print(f"[INFO] Converting to OpenVINO IR...")
    
    core = ov.Core()
    model = core.read_model(str(tflite_path))
    
    # Save with FP16 compression
    save_model(model, str(output_path), compress_to_fp16=True)
    
    print(f"[INFO] Saved: {output_path}")
    return output_path

def test_model(model_path: Path):
    """Test model with a real image."""
    import openvino as ov
    import numpy as np
    import cv2
    
    core = ov.Core()
    model = core.read_model(str(model_path))
    compiled = core.compile_model(model, "GPU")
    
    # Create test image with a person-like shape
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    # Draw a simple stick figure
    cv2.circle(img, (128, 40), 20, (255, 200, 150), -1)  # head
    cv2.line(img, (128, 60), (128, 150), (200, 200, 200), 5)  # body
    cv2.line(img, (128, 80), (80, 120), (200, 200, 200), 5)  # left arm
    cv2.line(img, (128, 80), (176, 120), (200, 200, 200), 5)  # right arm
    cv2.line(img, (128, 150), (100, 230), (200, 200, 200), 5)  # left leg
    cv2.line(img, (128, 150), (156, 230), (200, 200, 200), 5)  # right leg
    
    # Convert to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    input_tensor = np.expand_dims(img_rgb, axis=0).astype(np.float32)
    
    # Run inference
    result = compiled(input_tensor)
    output = result[compiled.output(0)]
    
    print(f"\n[INFO] Model output shape: {output.shape}")
    print(f"[INFO] Output dtype: {output.dtype}")
    print(f"[INFO] Output range: [{output.min():.3f}, {output.max():.3f}]")
    
    # Print keypoints
    keypoints = output[0, 0]  # Shape: [17, 3]
    print("\nKeypoints (y, x, confidence):")
    names = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 
             'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow',
             'l_wrist', 'r_wrist', 'l_hip', 'r_hip',
             'l_knee', 'r_knee', 'l_ankle', 'r_ankle']
    
    for i, name in enumerate(names):
        y, x, conf = keypoints[i]
        print(f"  {name:12}: x={x:.3f} y={y:.3f} conf={conf:.3f}")
    
    # Check if keypoints are varied (not all same)
    xs = [keypoints[i][1] for i in range(17)]
    if max(xs) - min(xs) < 0.01:
        print("\n[WARNING] All keypoints have same X - model may not be working!")
        return False
    else:
        print("\n[SUCCESS] Keypoints look varied - model is working!")
        return True

if __name__ == "__main__":
    # Try to download FP16 version
    tflite = download_movenet_fp16()
    
    if tflite and tflite.exists():
        ir_path = convert_to_openvino(tflite)
        test_model(ir_path)
    else:
        print("[ERROR] Could not download model")
