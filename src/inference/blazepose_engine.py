"""
BlazePose OpenVINO Inference Engine.
Uses BlazePose model which provides real 3D world coordinates.
Based on geaxgx/openvino_blazepose and Google MediaPipe.
"""
import numpy as np
import cv2
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple, List
import time

try:
    import openvino as ov
    OPENVINO_AVAILABLE = True
except ImportError:
    OPENVINO_AVAILABLE = False
    print("[WARNING] OpenVINO not available")


@dataclass
class BlazePoseConfig:
    """BlazePose configuration."""
    model_type: str = "full"  # "lite", "full", or "heavy"
    device: str = "GPU"  # GPU uses XMX cores on Intel
    score_threshold: float = 0.5
    

# BlazePose landmark indices
class PoseLandmark:
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32


@dataclass
class Landmark3D:
    """Single 3D landmark with world coordinates."""
    x: float  # meters, left-right
    y: float  # meters, up-down
    z: float  # meters, depth
    visibility: float
    presence: float


@dataclass
class BlazePoseResult:
    """Result from BlazePose inference."""
    landmarks_3d: List[Landmark3D]  # 33 landmarks in world coordinates (meters)
    landmarks_2d: np.ndarray  # 33x2 normalized screen coordinates
    score: float
    timestamp: float


class BlazePoseEngine:
    """
    BlazePose inference engine using OpenVINO.
    Provides real 3D world coordinates in meters.
    
    The 3D coordinates are relative to the hip center:
    - Origin (0,0,0) is at the center between left and right hip
    - X: positive = right, negative = left
    - Y: positive = up, negative = down
    - Z: positive = toward camera, negative = away from camera
    """
    
    def __init__(self, config: BlazePoseConfig = None):
        self.config = config or BlazePoseConfig()
        self.core = None
        self.pose_detector = None
        self.landmark_model = None
        self.is_initialized = False
        
        # ROI tracking state
        self.roi = None
        self.use_roi = False
        
    def initialize(self, models_dir: str = "models") -> bool:
        """Initialize the BlazePose models."""
        if not OPENVINO_AVAILABLE:
            print("[ERROR] OpenVINO not available")
            return False
            
        models_path = Path(models_dir)
        
        # Check for BlazePose models
        detector_path = models_path / "pose_detection_FP16.xml"
        landmark_paths = {
            "lite": models_path / "pose_landmark_lite_FP16.xml",
            "full": models_path / "pose_landmark_full_FP16.xml",
            "heavy": models_path / "pose_landmark_heavy_FP16.xml",
        }
        
        # Fall back to FP32 if FP16 not available
        if not detector_path.exists():
            detector_path = models_path / "pose_detection_FP32.xml"
        
        landmark_path = landmark_paths.get(self.config.model_type)
        if landmark_path and not landmark_path.exists():
            # Try FP32
            landmark_path = models_path / f"pose_landmark_{self.config.model_type}_FP32.xml"
        
        if not detector_path.exists():
            print(f"[ERROR] Pose detection model not found: {detector_path}")
            print("[INFO] Please download BlazePose models for OpenVINO")
            return False
            
        if not landmark_path or not landmark_path.exists():
            print(f"[ERROR] Landmark model not found: {landmark_path}")
            return False
        
        try:
            print(f"[INFO] Initializing BlazePose with OpenVINO...")
            self.core = ov.Core()
            
            # Get available devices
            devices = self.core.available_devices
            print(f"[INFO] Available devices: {devices}")
            
            # Load and compile pose detection model
            print(f"[INFO] Loading pose detector: {detector_path}")
            detector_model = self.core.read_model(str(detector_path))
            self.pose_detector = self.core.compile_model(detector_model, self.config.device)
            
            # Load and compile landmark model
            print(f"[INFO] Loading landmark model: {landmark_path}")
            landmark_model = self.core.read_model(str(landmark_path))
            self.landmark_model = self.core.compile_model(landmark_model, self.config.device)
            
            # Get input/output info
            self.detector_input = self.pose_detector.input(0)
            self.detector_outputs = [self.pose_detector.output(i) for i in range(len(self.pose_detector.outputs))]
            
            self.landmark_input = self.landmark_model.input(0)
            self.landmark_outputs = [self.landmark_model.output(i) for i in range(len(self.landmark_model.outputs))]
            
            print(f"[INFO] BlazePose initialized on {self.config.device}")
            print(f"[INFO] Model type: {self.config.model_type}")
            self.is_initialized = True
            return True
            
        except Exception as e:
            print(f"[ERROR] Failed to initialize BlazePose: {e}")
            return False
    
    def process_frame(self, frame: np.ndarray) -> Optional[BlazePoseResult]:
        """
        Process a frame and return 3D pose landmarks.
        
        Args:
            frame: BGR image from camera
            
        Returns:
            BlazePoseResult with 3D world coordinates, or None if no pose detected
        """
        if not self.is_initialized:
            return None
            
        timestamp = time.time()
        h, w = frame.shape[:2]
        
        # Step 1: Detect pose ROI (or use previous if tracking)
        if not self.use_roi or self.roi is None:
            detection = self._detect_pose(frame)
            if detection is None:
                self.use_roi = False
                return None
            self.roi = detection
        
        # Step 2: Crop and process ROI for landmarks
        landmarks_result = self._process_landmarks(frame, self.roi)
        
        if landmarks_result is None:
            self.use_roi = False
            return None
        
        landmarks_3d, landmarks_2d, score = landmarks_result
        
        # Update ROI for next frame based on landmarks
        if score > self.config.score_threshold:
            self.roi = self._update_roi_from_landmarks(landmarks_2d, w, h)
            self.use_roi = True
        else:
            self.use_roi = False
        
        # Convert to Landmark3D objects
        landmarks_3d_list = []
        for i in range(33):
            landmarks_3d_list.append(Landmark3D(
                x=float(landmarks_3d[i, 0]),
                y=float(landmarks_3d[i, 1]),
                z=float(landmarks_3d[i, 2]),
                visibility=float(landmarks_3d[i, 3]) if landmarks_3d.shape[1] > 3 else 1.0,
                presence=float(landmarks_3d[i, 4]) if landmarks_3d.shape[1] > 4 else 1.0,
            ))
        
        return BlazePoseResult(
            landmarks_3d=landmarks_3d_list,
            landmarks_2d=landmarks_2d,
            score=score,
            timestamp=timestamp
        )
    
    def _detect_pose(self, frame: np.ndarray) -> Optional[dict]:
        """Run pose detection to find person ROI."""
        # Resize for detection model (224x224 or 128x128 depending on model)
        input_shape = self.detector_input.shape
        input_h, input_w = input_shape[2], input_shape[3] if len(input_shape) == 4 else (input_shape[1], input_shape[2])
        
        # Preprocess
        img = cv2.resize(frame, (input_w, input_h))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 127.5 - 1.0  # Normalize to [-1, 1]
        img = np.expand_dims(img, 0)
        
        if len(input_shape) == 4:
            img = np.transpose(img, (0, 3, 1, 2))  # NHWC -> NCHW
        
        # Run detection
        results = self.pose_detector([img])
        
        # Parse detection results (format depends on model version)
        # This is simplified - actual parsing needs to match model output
        # For now, return full frame as ROI
        return {
            'xmin': 0, 'ymin': 0,
            'xmax': 1, 'ymax': 1,
            'score': 1.0
        }
    
    def _process_landmarks(self, frame: np.ndarray, roi: dict) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        """Process landmarks within ROI."""
        h, w = frame.shape[:2]
        
        # Crop ROI (simplified - using full frame for now)
        input_shape = self.landmark_input.shape
        input_size = input_shape[2] if len(input_shape) == 4 else input_shape[1]
        
        # Preprocess
        img = cv2.resize(frame, (input_size, input_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0  # Normalize to [0, 1]
        img = np.expand_dims(img, 0)
        
        if len(input_shape) == 4 and input_shape[1] == 3:
            img = np.transpose(img, (0, 3, 1, 2))  # NHWC -> NCHW
        
        # Run landmark model
        results = self.landmark_model([img])
        
        # Parse outputs
        # BlazePose outputs: landmarks (195 = 39*5), world_landmarks (117 = 39*3), ...
        # The exact output parsing depends on model version
        
        # Find the world landmarks output (should be 117 or 99 values for 33 3D points)
        world_landmarks = None
        screen_landmarks = None
        score = 1.0
        
        for i, output in enumerate(results):
            arr = np.array(output)
            flat = arr.flatten()
            
            # World landmarks: 33 points * 3 coords = 99 values (or 39*3=117 with extra points)
            if len(flat) == 99 or len(flat) == 117:
                num_points = len(flat) // 3
                world_landmarks = flat[:99].reshape(33, 3)  # Take first 33 points
            # Screen landmarks: 33 points * 5 values = 165 (or 39*5=195)
            elif len(flat) == 165 or len(flat) == 195:
                num_points = min(33, len(flat) // 5)
                temp = flat[:num_points * 5].reshape(num_points, 5)
                screen_landmarks = temp[:, :2]  # x, y
            # Score
            elif len(flat) == 1:
                score = float(flat[0])
        
        if world_landmarks is None:
            # Fallback: generate pseudo-3D from 2D
            print("[WARNING] World landmarks not found, using fallback")
            return None
        
        # Ensure we have screen landmarks
        if screen_landmarks is None:
            screen_landmarks = np.zeros((33, 2))
        
        # Pad to include visibility/presence if not present
        if world_landmarks.shape[1] == 3:
            world_landmarks = np.hstack([
                world_landmarks,
                np.ones((33, 2))  # visibility, presence
            ])
        
        return world_landmarks, screen_landmarks, score
    
    def _update_roi_from_landmarks(self, landmarks_2d: np.ndarray, w: int, h: int) -> dict:
        """Update ROI based on detected landmarks for next frame."""
        if len(landmarks_2d) == 0:
            return {'xmin': 0, 'ymin': 0, 'xmax': 1, 'ymax': 1, 'score': 1.0}
        
        # Find bounding box of landmarks with padding
        xmin = max(0, np.min(landmarks_2d[:, 0]) - 0.1)
        xmax = min(1, np.max(landmarks_2d[:, 0]) + 0.1)
        ymin = max(0, np.min(landmarks_2d[:, 1]) - 0.1)
        ymax = min(1, np.max(landmarks_2d[:, 1]) + 0.1)
        
        return {'xmin': xmin, 'ymin': ymin, 'xmax': xmax, 'ymax': ymax, 'score': 1.0}
    
    def get_body_trackers(self, result: BlazePoseResult) -> dict:
        """
        Convert BlazePose result to VR tracker positions.
        Returns positions in meters relative to hip center.
        
        For VR:
        - Hip is at center (0, 0, 0) in BlazePose coordinates
        - We need to offset Y so floor is at 0
        """
        if result is None:
            return {}
        
        lm = result.landmarks_3d
        
        # Calculate hip center (origin in BlazePose)
        hip_center_y = (lm[PoseLandmark.LEFT_HIP].y + lm[PoseLandmark.RIGHT_HIP].y) / 2
        
        # Estimate floor level from ankles
        ankle_y = min(lm[PoseLandmark.LEFT_ANKLE].y, lm[PoseLandmark.RIGHT_ANKLE].y)
        
        def landmark_to_vr(landmark: Landmark3D) -> Tuple[float, float, float]:
            """Convert BlazePose landmark to VR coordinates."""
            # BlazePose: origin at hip, Y up is negative
            # VR: origin at floor, Y up is positive
            x = -landmark.x  # Mirror X
            y = -landmark.y - ankle_y  # Flip Y, offset to floor
            z = -landmark.z  # Flip Z (toward camera)
            return (x, y, z)
        
        trackers = {
            'hip': landmark_to_vr(Landmark3D(
                x=(lm[PoseLandmark.LEFT_HIP].x + lm[PoseLandmark.RIGHT_HIP].x) / 2,
                y=(lm[PoseLandmark.LEFT_HIP].y + lm[PoseLandmark.RIGHT_HIP].y) / 2,
                z=(lm[PoseLandmark.LEFT_HIP].z + lm[PoseLandmark.RIGHT_HIP].z) / 2,
                visibility=1.0, presence=1.0
            )),
            'left_foot': landmark_to_vr(lm[PoseLandmark.LEFT_ANKLE]),
            'right_foot': landmark_to_vr(lm[PoseLandmark.RIGHT_ANKLE]),
            'left_knee': landmark_to_vr(lm[PoseLandmark.LEFT_KNEE]),
            'right_knee': landmark_to_vr(lm[PoseLandmark.RIGHT_KNEE]),
            'chest': landmark_to_vr(Landmark3D(
                x=(lm[PoseLandmark.LEFT_SHOULDER].x + lm[PoseLandmark.RIGHT_SHOULDER].x) / 2,
                y=(lm[PoseLandmark.LEFT_SHOULDER].y + lm[PoseLandmark.RIGHT_SHOULDER].y) / 2,
                z=(lm[PoseLandmark.LEFT_SHOULDER].z + lm[PoseLandmark.RIGHT_SHOULDER].z) / 2,
                visibility=1.0, presence=1.0
            )),
            'left_elbow': landmark_to_vr(lm[PoseLandmark.LEFT_ELBOW]),
            'right_elbow': landmark_to_vr(lm[PoseLandmark.RIGHT_ELBOW]),
        }
        
        return trackers


if __name__ == "__main__":
    # Test the BlazePose engine
    print("Testing BlazePose Engine...")
    
    config = BlazePoseConfig(model_type="full", device="GPU")
    engine = BlazePoseEngine(config)
    
    if not engine.initialize("models"):
        print("[ERROR] Failed to initialize. Please download BlazePose models.")
        print("Download from: https://github.com/geaxgx/openvino_blazepose")
        exit(1)
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        result = engine.process_frame(frame)
        
        if result:
            trackers = engine.get_body_trackers(result)
            
            # Draw landmarks
            h, w = frame.shape[:2]
            for lm in result.landmarks_3d[:33]:
                # Use screen coords approximation
                x = int((0.5 - lm.x) * w * 0.5 + w / 2)
                y = int((lm.y + 0.5) * h)
                cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
            
            # Print hip position
            if 'hip' in trackers:
                print(f"Hip: {trackers['hip']}")
        
        cv2.imshow("BlazePose Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
