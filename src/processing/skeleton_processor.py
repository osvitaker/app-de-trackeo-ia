"""
Main skeleton processor pipeline.
Orchestrates: Raw Pose → Smoothing → Prediction → Occlusion → Validation → 3D Conversion
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional
import time
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from models import TrackerData, SkeletonFrame, RawPoseData, Keypoint2D
from processing.filters import OneEuroFilter, OneEuroFilterConfig, OneEuroFilter3D
from processing.occlusion import OcclusionResolver, OcclusionConfig, BiomechanicalValidator


@dataclass
class ProcessorConfig:
    """Configuration for skeleton processor."""
    confidence_threshold: float = 0.3
    smoothing: OneEuroFilterConfig = None
    occlusion: OcclusionConfig = None
    camera_height: float = 1.2  # Camera height from floor in meters
    camera_distance: float = 2.0  # Distance from camera to tracking area
    
    def __post_init__(self):
        if self.smoothing is None:
            self.smoothing = OneEuroFilterConfig(min_cutoff=1.0, beta=0.007)
        if self.occlusion is None:
            self.occlusion = OcclusionConfig()


class SkeletonProcessor:
    """
    Main processing pipeline for skeleton data.
    Converts 2D pose keypoints to 3D VR-ready skeleton.
    """
    
    def __init__(self, config: ProcessorConfig = None):
        self.config = config or ProcessorConfig()
        
        # Per-joint smoothing filters
        self.smoothers = {
            'hip': OneEuroFilter3D(self.config.smoothing),
            'left_knee': OneEuroFilter3D(self.config.smoothing),
            'right_knee': OneEuroFilter3D(self.config.smoothing),
            'left_ankle': OneEuroFilter3D(self.config.smoothing),
            'right_ankle': OneEuroFilter3D(self.config.smoothing),
        }
        
        # Occlusion resolver
        self.occlusion_resolver = OcclusionResolver(self.config.occlusion)
        
        # Biomechanical validator
        self.biomech_validator = BiomechanicalValidator()
        
        # Frame counter
        self.frame_id = 0
        
        # Calibration data
        self.floor_offset = 0.0
        self.scale_factor = 1.0
        self.is_calibrated = False
        
    def process(self, raw_pose: RawPoseData) -> SkeletonFrame:
        """
        Process raw 2D pose data into 3D skeleton.
        
        Pipeline:
        1. Extract lower body keypoints
        2. Convert 2D → 3D (pseudo-depth)
        3. Apply smoothing filters
        4. Resolve occlusions
        5. Validate biomechanics
        """
        t = raw_pose.timestamp
        self.frame_id += 1
        
        # Step 1: Extract lower body
        lower_body = raw_pose.get_lower_body_keypoints()
        
        # Step 2: Convert to 3D coordinates
        skeleton_raw = self._convert_to_3d(lower_body, t)
        
        # Step 3: Apply smoothing
        skeleton_smooth = self._apply_smoothing(skeleton_raw, t)
        
        # Step 4: Resolve occlusions
        skeleton_resolved = self.occlusion_resolver.resolve(skeleton_smooth, t)
        
        # Step 5: Validate biomechanics
        skeleton_valid = self.biomech_validator.validate(skeleton_resolved)
        
        skeleton_valid.frame_id = self.frame_id
        
        return skeleton_valid
    
    def _convert_to_3d(self, keypoints: dict[str, Keypoint2D], t: float) -> SkeletonFrame:
        """
        Convert 2D keypoints to 3D world coordinates.
        Coordinates are relative to the user's position (0,0,0 = user center).
        - X: horizontal position (left-right), small values like -0.3 to 0.3
        - Y: vertical position (up from floor), 0 = floor, ~1.0 = hip height
        - Z: forward/backward offset, should stay near 0
        """
        hip_kp = keypoints['hip_center']
        
        # Estimate body scale from hip width
        hip_width = abs(keypoints['left_hip'].x - keypoints['right_hip'].x)
        body_scale = max(hip_width * 2.5, 0.3)  # Approximate body width in meters
        
        def kp_to_3d(kp: Keypoint2D, base_y: float = 0.0) -> tuple[float, float, float]:
            """Convert single keypoint to 3D as offset from HMD.
            For Follow mode: Y=0 is HMD, negative = below HMD
            """
            # X: left-right offset from center of body
            x = (kp.x - 0.5) * body_scale
            
            # Y: offset from HMD (headset)
            # HMD is at top of image (kp.y ≈ 0.1), feet at bottom (kp.y ≈ 0.95)
            # Map so that: head (y≈0.1) -> 0, hip (y≈0.5) -> -0.6, feet (y≈0.95) -> -1.6
            y = -(kp.y - 0.1) * 1.8  # Offset from head position
            
            # Z: forward/back offset (small)
            z = 0.0
            
            return (x, y, z)
        
        # Convert all joints
        hip_pos = kp_to_3d(hip_kp)
        
        return SkeletonFrame(
            hip=TrackerData(position=hip_pos, confidence=hip_kp.confidence, timestamp=t),
            left_ankle=TrackerData(
                position=kp_to_3d(keypoints['left_ankle']),
                confidence=keypoints['left_ankle'].confidence,
                timestamp=t
            ),
            right_ankle=TrackerData(
                position=kp_to_3d(keypoints['right_ankle']),
                confidence=keypoints['right_ankle'].confidence,
                timestamp=t
            ),
            left_knee=TrackerData(
                position=kp_to_3d(keypoints['left_knee']),
                confidence=keypoints['left_knee'].confidence,
                timestamp=t
            ),
            right_knee=TrackerData(
                position=kp_to_3d(keypoints['right_knee']),
                confidence=keypoints['right_knee'].confidence,
                timestamp=t
            ),
            timestamp=t
        )
    
    def _apply_smoothing(self, skeleton: SkeletonFrame, t: float) -> SkeletonFrame:
        """Apply One-Euro smoothing to all joints."""
        
        def smooth_tracker(tracker: TrackerData, joint_name: str) -> TrackerData:
            if tracker is None:
                return None
            smoothed_pos = self.smoothers[joint_name].filter(tracker.position, t)
            return TrackerData(
                position=smoothed_pos,
                rotation=tracker.rotation,
                confidence=tracker.confidence,
                timestamp=t
            )
        
        return SkeletonFrame(
            hip=smooth_tracker(skeleton.hip, 'hip'),
            left_ankle=smooth_tracker(skeleton.left_ankle, 'left_ankle'),
            right_ankle=smooth_tracker(skeleton.right_ankle, 'right_ankle'),
            left_knee=smooth_tracker(skeleton.left_knee, 'left_knee'),
            right_knee=smooth_tracker(skeleton.right_knee, 'right_knee'),
            timestamp=t,
            frame_id=skeleton.frame_id
        )
    
    def calibrate(self, standing_pose: RawPoseData):
        """
        Calibrate processor with user in T-pose or standing position.
        Sets floor level and scale factor.
        """
        lower_body = standing_pose.get_lower_body_keypoints()
        
        # Find lowest point (ankles) to set floor
        left_y = lower_body['left_ankle'].y
        right_y = lower_body['right_ankle'].y
        floor_y = max(left_y, right_y)  # Higher Y = lower in image
        
        # Adjust floor offset so ankles are at y=0
        self.floor_offset = -0.1  # Small offset to put feet slightly above floor
        
        # Estimate scale from hip width
        hip_width_norm = abs(lower_body['left_hip'].x - lower_body['right_hip'].x)
        expected_hip_width = 0.25  # meters
        self.scale_factor = expected_hip_width / max(hip_width_norm * self.config.camera_distance, 0.1)
        
        # Calibrate biomechanics
        skeleton = self._convert_to_3d(lower_body, time.time())
        self.biomech_validator.calibrate(skeleton)
        
        self.is_calibrated = True
        print(f"[INFO] Calibration complete. Scale: {self.scale_factor:.2f}")
    
    def reset(self):
        """Reset all filters and state."""
        for smoother in self.smoothers.values():
            smoother.reset()
        self.occlusion_resolver.reset()
        self.frame_id = 0


if __name__ == "__main__":
    # Test skeleton processor
    from models import Keypoint2D
    
    config = ProcessorConfig()
    processor = SkeletonProcessor(config)
    
    # Create synthetic pose data
    def create_test_pose(t: float) -> RawPoseData:
        offset = np.sin(t) * 0.05
        keypoints = []
        
        # MoveNet has 17 keypoints
        positions = [
            (0.5, 0.1),   # nose
            (0.48, 0.08), (0.52, 0.08),  # eyes
            (0.45, 0.1), (0.55, 0.1),    # ears
            (0.4, 0.25), (0.6, 0.25),    # shoulders
            (0.35, 0.4), (0.65, 0.4),    # elbows
            (0.3, 0.5), (0.7, 0.5),      # wrists
            (0.45, 0.5 + offset), (0.55, 0.5 + offset),  # hips
            (0.43, 0.7 + offset), (0.57, 0.7 + offset),  # knees
            (0.42, 0.9 + offset), (0.58, 0.9 + offset),  # ankles
        ]
        
        for x, y in positions:
            keypoints.append(Keypoint2D(x=x, y=y, confidence=0.9))
        
        return RawPoseData(keypoints=keypoints, timestamp=t)
    
    print("Testing SkeletonProcessor...")
    
    # Process multiple frames
    for i in range(30):
        t = i / 30.0
        raw_pose = create_test_pose(t)
        skeleton = processor.process(raw_pose)
        
        print(f"Frame {i}: hip=({skeleton.hip.position[0]:.2f}, {skeleton.hip.position[1]:.2f}, {skeleton.hip.position[2]:.2f})")
    
    print("\nTest complete!")
