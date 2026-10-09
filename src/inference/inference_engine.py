"""
OpenVINO inference engine for pose estimation.
Optimized for Intel Arc GPU with XMX cores (FP16/INT8).
"""
import numpy as np
import time
from dataclasses import dataclass
from typing import Optional
from pathlib import Path

try:
    from openvino import Core, CompiledModel
    OPENVINO_AVAILABLE = True
except ImportError:
    OPENVINO_AVAILABLE = False
    print("[WARNING] OpenVINO not installed. Run: pip install openvino")

import sys
sys.path.append(str(Path(__file__).parent.parent))
from models import Keypoint2D, RawPoseData


@dataclass
class InferenceConfig:
    """Inference engine configuration."""
    model_path: str = "models/movenet_thunder_fp16.xml"
    device: str = "GPU"  # GPU for Intel Arc, CPU as fallback
    precision: str = "FP16"
    input_size: tuple[int, int] = (256, 256)  # MoveNet Thunder input


class PoseInferenceEngine:
    """
    OpenVINO-based pose estimation inference.
    Designed for MoveNet Thunder model on Intel Arc GPU.
    """
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        self.core: Optional[Core] = None
        self.model: Optional[CompiledModel] = None
        self.input_name: str = ""
        self.output_name: str = ""
        self.inference_time_ms: float = 0.0
        
    def initialize(self) -> bool:
        """Load and compile model for target device."""
        if not OPENVINO_AVAILABLE:
            print("[ERROR] OpenVINO not available")
            return False
            
        try:
            self.core = Core()
            
            # List available devices
            devices = self.core.available_devices
            print(f"[INFO] Available devices: {devices}")
            
            # Check if requested device is available
            target_device = self.config.device
            if target_device not in devices:
                print(f"[WARNING] {target_device} not available, falling back to CPU")
                target_device = "CPU"
            
            # Load model
            model_path = Path(self.config.model_path)
            if not model_path.exists():
                print(f"[ERROR] Model not found: {model_path}")
                print("[INFO] Please download and convert MoveNet model first.")
                return False
                
            print(f"[INFO] Loading model from {model_path}...")
            model = self.core.read_model(str(model_path))
            
            # Compile for target device
            print(f"[INFO] Compiling model for {target_device}...")
            self.model = self.core.compile_model(model, target_device)
            
            # Get input/output info
            self.input_name = self.model.input(0).any_name
            self.output_name = self.model.output(0).any_name
            
            input_shape = self.model.input(0).shape
            print(f"[INFO] Model loaded. Input shape: {input_shape}")
            
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to initialize inference engine: {e}")
            return False
    
    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for model input.
        - Resize to model input size
        - Convert BGR to RGB
        - Normalize to 0-255 int32 (MoveNet format)
        """
        import cv2
        
        h, w = self.config.input_size
        
        # Resize maintaining aspect ratio with padding
        frame_h, frame_w = frame.shape[:2]
        scale = min(h / frame_h, w / frame_w)
        new_h, new_w = int(frame_h * scale), int(frame_w * scale)
        
        resized = cv2.resize(frame, (new_w, new_h))
        
        # Pad to target size
        pad_h = (h - new_h) // 2
        pad_w = (w - new_w) // 2
        
        padded = np.zeros((h, w, 3), dtype=np.uint8)
        padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized
        
        # BGR to RGB
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        
        # Add batch dimension - use float32 for FP16 model
        input_tensor = np.expand_dims(rgb, axis=0).astype(np.float32)
        
        return input_tensor
    
    def postprocess(self, output: np.ndarray, timestamp: float) -> RawPoseData:
        """
        Convert model output to RawPoseData.
        MoveNet output shape: [1, 1, 17, 3] -> (y, x, confidence) for each keypoint
        """
        # Extract keypoints from output
        keypoints_raw = output[0, 0]  # Shape: [17, 3]
        
        keypoints = []
        for i in range(17):
            y, x, conf = keypoints_raw[i]
            keypoints.append(Keypoint2D(
                x=float(x),
                y=float(y),
                confidence=float(conf)
            ))
        
        return RawPoseData(keypoints=keypoints, timestamp=timestamp)
    
    def infer(self, frame: np.ndarray) -> Optional[RawPoseData]:
        """
        Run inference on a single frame.
        Returns RawPoseData with 17 keypoints.
        """
        if self.model is None:
            return None
            
        start_time = time.time()
        
        # Preprocess
        input_tensor = self.preprocess(frame)
        
        # Run inference
        result = self.model({self.input_name: input_tensor})
        output = result[self.output_name]
        
        # Calculate inference time
        self.inference_time_ms = (time.time() - start_time) * 1000
        
        # Postprocess
        return self.postprocess(output, start_time)
    
    def get_inference_time_ms(self) -> float:
        """Get last inference time in milliseconds."""
        return self.inference_time_ms


class MockInferenceEngine:
    """
    Mock inference engine for testing without OpenVINO/model.
    Generates synthetic pose data.
    """
    
    def __init__(self, config: InferenceConfig):
        self.config = config
        self.inference_time_ms = 0.0
        self.frame_count = 0
        
    def initialize(self) -> bool:
        print("[INFO] Using MOCK inference engine (no real model)")
        return True
    
    def infer(self, frame: np.ndarray) -> RawPoseData:
        """Generate synthetic keypoints for testing."""
        start_time = time.time()
        self.frame_count += 1
        
        # Simulate inference time
        time.sleep(0.010)  # 10ms simulated inference
        
        # Generate oscillating keypoints for testing
        t = self.frame_count * 0.05
        base_y = 0.5 + 0.1 * np.sin(t)
        
        keypoints = []
        for i in range(17):
            # Approximate keypoint positions
            if i <= 4:  # Head
                x, y = 0.5, 0.15
            elif i <= 10:  # Arms
                x = 0.3 if i % 2 == 0 else 0.7
                y = 0.35
            elif i <= 12:  # Hips
                x = 0.4 if i == 11 else 0.6
                y = base_y
            elif i <= 14:  # Knees
                x = 0.4 if i == 13 else 0.6
                y = base_y + 0.15 + 0.05 * np.sin(t + i)
            else:  # Ankles
                x = 0.4 if i == 15 else 0.6
                y = base_y + 0.30 + 0.03 * np.sin(t + i)
            
            keypoints.append(Keypoint2D(x=x, y=y, confidence=0.8 + 0.15 * np.random.random()))
        
        self.inference_time_ms = (time.time() - start_time) * 1000
        
        return RawPoseData(keypoints=keypoints, timestamp=start_time)
    
    def get_inference_time_ms(self) -> float:
        return self.inference_time_ms


def create_inference_engine(config: InferenceConfig, use_mock: bool = False):
    """Factory function to create inference engine."""
    if use_mock or not OPENVINO_AVAILABLE:
        return MockInferenceEngine(config)
    return PoseInferenceEngine(config)


if __name__ == "__main__":
    # Test inference engine
    config = InferenceConfig()
    engine = create_inference_engine(config, use_mock=True)
    
    if engine.initialize():
        # Create dummy frame
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        for i in range(10):
            result = engine.infer(dummy_frame)
            print(f"Frame {i}: {len(result.keypoints)} keypoints, "
                  f"inference: {engine.get_inference_time_ms():.1f}ms")
            
            # Print lower body keypoints
            lower_body = result.get_lower_body_keypoints()
            for name, kp in lower_body.items():
                print(f"  {name}: ({kp.x:.2f}, {kp.y:.2f}) conf={kp.confidence:.2f}")
