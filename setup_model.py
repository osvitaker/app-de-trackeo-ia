"""
Model download and conversion script.
Downloads MoveNet Thunder from TensorFlow Hub and converts to OpenVINO IR format.
"""
import os
import sys
import shutil
from pathlib import Path
import urllib.request
import zipfile


def download_movenet_tflite():
    """Download MoveNet Thunder TFLite model directly."""
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(exist_ok=True)
    
    tflite_path = models_dir / "movenet_thunder.tflite"
    
    if tflite_path.exists():
        print(f"[INFO] Model already exists: {tflite_path}")
        return tflite_path
    
    # Direct download URL for MoveNet Thunder TFLite
    url = "https://tfhub.dev/google/lite-model/movenet/singlepose/thunder/tflite/int8/4?lite-format=tflite"
    
    print(f"[INFO] Downloading MoveNet Thunder...")
    print(f"[INFO] URL: {url}")
    
    try:
        # Download with progress
        def reporthook(count, block_size, total_size):
            percent = int(count * block_size * 100 / total_size) if total_size > 0 else 0
            print(f"\r[INFO] Progress: {percent}%", end="")
        
        urllib.request.urlretrieve(url, tflite_path, reporthook)
        print(f"\n[INFO] Downloaded to: {tflite_path}")
        return tflite_path
        
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        print("\n[INFO] Manual download instructions:")
        print("1. Go to: https://tfhub.dev/google/lite-model/movenet/singlepose/thunder/tflite/int8/4")
        print("2. Click 'Download' button")
        print(f"3. Save as: {tflite_path}")
        return None


def convert_to_openvino(tflite_path: Path):
    """Convert TFLite model to OpenVINO IR format."""
    try:
        from openvino.tools import mo
        from openvino import save_model
        import openvino as ov
    except ImportError:
        print("[ERROR] OpenVINO not installed. Run: pip install openvino openvino-dev")
        return None
    
    models_dir = tflite_path.parent
    output_path = models_dir / "movenet_thunder_fp16.xml"
    
    if output_path.exists():
        print(f"[INFO] OpenVINO model already exists: {output_path}")
        return output_path
    
    print(f"[INFO] Converting to OpenVINO IR (FP16)...")
    
    try:
        # Load TFLite model
        core = ov.Core()
        model = core.read_model(str(tflite_path))
        
        # Convert to FP16
        from openvino.runtime import serialize
        from openvino import save_model
        
        # Save as FP16
        save_model(model, str(output_path), compress_to_fp16=True)
        
        print(f"[INFO] Converted to: {output_path}")
        return output_path
        
    except Exception as e:
        print(f"[ERROR] Conversion failed: {e}")
        print("\n[INFO] Trying alternative conversion method...")
        
        try:
            # Alternative: use Model Optimizer directly
            import subprocess
            result = subprocess.run([
                sys.executable, "-m", "openvino.tools.mo",
                "--input_model", str(tflite_path),
                "--output_dir", str(models_dir),
                "--model_name", "movenet_thunder_fp16",
                "--compress_to_fp16"
            ], capture_output=True, text=True)
            
            if result.returncode == 0:
                print(f"[INFO] Converted to: {output_path}")
                return output_path
            else:
                print(f"[ERROR] {result.stderr}")
                
        except Exception as e2:
            print(f"[ERROR] Alternative method failed: {e2}")
            
    return None


def verify_model(model_path: Path):
    """Verify the model works with OpenVINO."""
    try:
        import openvino as ov
        import numpy as np
        
        core = ov.Core()
        
        # Check available devices
        print(f"\n[INFO] Available devices: {core.available_devices}")
        
        # Load model
        model = core.read_model(str(model_path))
        
        # Get input info
        input_layer = model.input(0)
        print(f"[INFO] Input shape: {input_layer.shape}")
        print(f"[INFO] Input dtype: {input_layer.element_type}")
        
        # Try to compile for GPU
        device = "GPU" if "GPU" in core.available_devices else "CPU"
        print(f"[INFO] Compiling for device: {device}")
        
        compiled = core.compile_model(model, device)
        
        # Run test inference
        input_shape = list(input_layer.shape)
        if input_shape[0] == -1:
            input_shape[0] = 1
        
        dummy_input = np.zeros(input_shape, dtype=np.int32)
        result = compiled(dummy_input)
        
        output = result[compiled.output(0)]
        print(f"[INFO] Output shape: {output.shape}")
        print(f"\n[SUCCESS] Model verified successfully on {device}!")
        
        return True
        
    except Exception as e:
        print(f"[ERROR] Verification failed: {e}")
        return False


def create_dummy_model():
    """Create a dummy model for testing when real model unavailable."""
    try:
        import openvino as ov
        from openvino import save_model
        import numpy as np
        
        models_dir = Path(__file__).parent / "models"
        models_dir.mkdir(exist_ok=True)
        output_path = models_dir / "movenet_thunder_fp16.xml"
        
        print("[INFO] Creating dummy model for testing...")
        
        # Create a simple model that matches MoveNet output format
        # Input: [1, 256, 256, 3] int32
        # Output: [1, 1, 17, 3] float32
        
        from openvino.runtime import opset10 as ops
        from openvino import Model, Type, Shape
        
        # Input parameter
        param = ops.parameter(Shape([1, 256, 256, 3]), Type.i32, name="input")
        
        # Simple operation to produce output shape
        # Reshape to [1, 1, 17, 3] with dummy values
        const_output = ops.constant(np.zeros((1, 1, 17, 3), dtype=np.float32))
        
        # Create model
        model = Model([const_output], [param], "dummy_movenet")
        
        # Save
        save_model(model, str(output_path))
        
        print(f"[INFO] Dummy model created: {output_path}")
        print("[WARNING] This is a dummy model - outputs won't be meaningful!")
        print("[WARNING] Download real model for actual tracking.")
        
        return output_path
        
    except Exception as e:
        print(f"[ERROR] Failed to create dummy model: {e}")
        return None


def main():
    print("=" * 50)
    print("MoveNet Model Setup for OpenVINO")
    print("=" * 50)
    
    models_dir = Path(__file__).parent / "models"
    ir_model_path = models_dir / "movenet_thunder_fp16.xml"
    
    # Check if model already exists
    if ir_model_path.exists():
        print(f"\n[INFO] Model found: {ir_model_path}")
        verify_model(ir_model_path)
        return
    
    # Try to download TFLite model
    print("\n[Step 1/3] Downloading model...")
    tflite_path = download_movenet_tflite()
    
    if tflite_path and tflite_path.exists():
        # Convert to OpenVINO
        print("\n[Step 2/3] Converting to OpenVINO IR...")
        ir_path = convert_to_openvino(tflite_path)
        
        if ir_path:
            # Verify
            print("\n[Step 3/3] Verifying model...")
            verify_model(ir_path)
        else:
            print("\n[INFO] Creating dummy model for testing...")
            create_dummy_model()
    else:
        print("\n[INFO] Download failed, creating dummy model...")
        dummy_path = create_dummy_model()
        if dummy_path:
            verify_model(dummy_path)


if __name__ == "__main__":
    main()
