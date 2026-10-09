"""
VR Coordinate Converter.
Transforms camera-space coordinates to VR world space.
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from models import TrackerData, SkeletonFrame


@dataclass
class CoordinateConfig:
    """Configuration for coordinate conversion."""
    # Camera position in VR space (meters)
    camera_position: tuple[float, float, float] = (0.0, 1.2, 2.0)  # x, y, z
    
    # Camera rotation (euler angles in degrees)
    camera_rotation: tuple[float, float, float] = (0.0, 180.0, 0.0)  # pitch, yaw, roll
    
    # Scale factor to adjust size
    scale: float = 1.0
    
    # Offset to align tracking space with VR playspace
    origin_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


class VRCoordinateConverter:
    """
    Converts skeleton positions from camera space to VR world space.
    
    Camera space:
    - Origin at camera
    - X: right
    - Y: down
    - Z: forward (into scene)
    
    VR space (Unity/SteamVR):
    - Origin at playspace center
    - X: right
    - Y: up
    - Z: forward
    """
    
    def __init__(self, config: CoordinateConfig = None):
        self.config = config or CoordinateConfig()
        self._update_transform_matrix()
        
    def _update_transform_matrix(self):
        """Calculate transformation matrix from camera to VR space."""
        # Rotation matrix from euler angles
        pitch, yaw, roll = [np.radians(a) for a in self.config.camera_rotation]
        
        # Rotation matrices
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(pitch), -np.sin(pitch)],
            [0, np.sin(pitch), np.cos(pitch)]
        ])
        
        Ry = np.array([
            [np.cos(yaw), 0, np.sin(yaw)],
            [0, 1, 0],
            [-np.sin(yaw), 0, np.cos(yaw)]
        ])
        
        Rz = np.array([
            [np.cos(roll), -np.sin(roll), 0],
            [np.sin(roll), np.cos(roll), 0],
            [0, 0, 1]
        ])
        
        # Combined rotation (yaw * pitch * roll)
        self.rotation_matrix = Ry @ Rx @ Rz
        
        # Translation vector
        self.translation = np.array(self.config.camera_position)
        
        # Origin offset
        self.offset = np.array(self.config.origin_offset)
        
    def transform_position(self, pos: tuple[float, float, float]) -> tuple[float, float, float]:
        """
        Transform a position from camera space to VR world space.
        """
        pos_array = np.array(pos)
        
        # Apply scale
        scaled = pos_array * self.config.scale
        
        # Apply rotation
        rotated = self.rotation_matrix @ scaled
        
        # Apply translation and offset
        transformed = rotated + self.translation + self.offset
        
        return tuple(transformed)
    
    def transform_skeleton(self, skeleton: SkeletonFrame) -> SkeletonFrame:
        """Transform entire skeleton to VR space."""
        
        def transform_tracker(tracker: TrackerData) -> TrackerData:
            if tracker is None:
                return None
            return TrackerData(
                position=self.transform_position(tracker.position),
                rotation=tracker.rotation,  # TODO: transform rotation
                confidence=tracker.confidence,
                timestamp=tracker.timestamp
            )
        
        return SkeletonFrame(
            hip=transform_tracker(skeleton.hip),
            left_ankle=transform_tracker(skeleton.left_ankle),
            right_ankle=transform_tracker(skeleton.right_ankle),
            left_knee=transform_tracker(skeleton.left_knee) if skeleton.left_knee else None,
            right_knee=transform_tracker(skeleton.right_knee) if skeleton.right_knee else None,
            timestamp=skeleton.timestamp,
            frame_id=skeleton.frame_id
        )
    
    def calibrate_from_hmd(self, hmd_position: tuple[float, float, float], hmd_rotation: tuple[float, float, float]):
        """
        Calibrate coordinate system based on HMD position.
        Aligns tracking space so user's position matches HMD.
        """
        # Calculate offset to center tracking on HMD
        self.config.origin_offset = (
            hmd_position[0],
            0.0,  # Keep Y at floor level
            hmd_position[2]
        )
        self._update_transform_matrix()
        print(f"[INFO] Calibrated to HMD position: {hmd_position}")
    
    def set_camera_position(self, position: tuple[float, float, float]):
        """Update camera position in VR space."""
        self.config.camera_position = position
        self._update_transform_matrix()
    
    def set_scale(self, scale: float):
        """Update scale factor."""
        self.config.scale = scale
        self._update_transform_matrix()


class SimpleVRConverter:
    """
    Simplified VR converter for cases where camera is directly in front of user.
    Assumes camera faces user and coordinates are already roughly aligned.
    """
    
    def __init__(self, floor_y: float = 0.0, forward_offset: float = 0.0):
        self.floor_y = floor_y
        self.forward_offset = forward_offset
        
    def transform_skeleton(self, skeleton: SkeletonFrame) -> SkeletonFrame:
        """Simple transform: flip Z (camera looks at user) and adjust floor."""
        
        def transform_pos(pos: tuple[float, float, float]) -> tuple[float, float, float]:
            x, y, z = pos
            return (
                x,                          # X stays same
                y - self.floor_y,           # Y adjusted to floor
                -z + self.forward_offset    # Z flipped (camera facing user)
            )
        
        def transform_tracker(tracker: TrackerData) -> TrackerData:
            if tracker is None:
                return None
            return TrackerData(
                position=transform_pos(tracker.position),
                rotation=tracker.rotation,
                confidence=tracker.confidence,
                timestamp=tracker.timestamp
            )
        
        return SkeletonFrame(
            hip=transform_tracker(skeleton.hip),
            left_ankle=transform_tracker(skeleton.left_ankle),
            right_ankle=transform_tracker(skeleton.right_ankle),
            left_knee=transform_tracker(skeleton.left_knee) if skeleton.left_knee else None,
            right_knee=transform_tracker(skeleton.right_knee) if skeleton.right_knee else None,
            timestamp=skeleton.timestamp,
            frame_id=skeleton.frame_id
        )


if __name__ == "__main__":
    # Test coordinate converter
    config = CoordinateConfig(
        camera_position=(0.0, 1.2, 2.0),
        camera_rotation=(0.0, 180.0, 0.0)
    )
    
    converter = VRCoordinateConverter(config)
    
    # Test single point
    camera_pos = (0.5, 0.3, 1.0)
    vr_pos = converter.transform_position(camera_pos)
    print(f"Camera: {camera_pos} -> VR: {vr_pos}")
    
    # Test skeleton
    test_skeleton = SkeletonFrame(
        hip=TrackerData(position=(0.0, 0.0, 1.0), confidence=0.9),
        left_ankle=TrackerData(position=(-0.15, -0.8, 1.0), confidence=0.85),
        right_ankle=TrackerData(position=(0.15, -0.8, 1.0), confidence=0.88),
    )
    
    vr_skeleton = converter.transform_skeleton(test_skeleton)
    print(f"\nTransformed skeleton:")
    print(f"  Hip: {vr_skeleton.hip.position}")
    print(f"  Left ankle: {vr_skeleton.left_ankle.position}")
    print(f"  Right ankle: {vr_skeleton.right_ankle.position}")
