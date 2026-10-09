"""
Data models for VR body tracking system.
Defines skeleton structure and tracker data compatible with VRChat.
"""
from dataclasses import dataclass, field
from typing import Optional
import time


@dataclass
class TrackerData:
    """Single tracker/joint data with position, rotation, and metadata."""
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)  # x, y, z in meters
    rotation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # quaternion (w, x, y, z)
    confidence: float = 0.0  # 0.0 - 1.0
    timestamp: float = field(default_factory=time.time)
    
    def is_valid(self, threshold: float = 0.3) -> bool:
        """Check if tracker data is valid based on confidence threshold."""
        return self.confidence >= threshold


@dataclass
class Keypoint2D:
    """2D keypoint from pose estimation model."""
    x: float  # normalized 0-1
    y: float  # normalized 0-1
    confidence: float
    
    def to_pixel(self, width: int, height: int) -> tuple[int, int]:
        """Convert normalized coordinates to pixel coordinates."""
        return (int(self.x * width), int(self.y * height))


@dataclass 
class SkeletonFrame:
    """
    Complete skeleton frame with all tracked joints.
    Minimum joints for VRChat FBT: hip, left_ankle, right_ankle
    """
    # Required for VRChat FBT (3-point tracking)
    hip: TrackerData = field(default_factory=TrackerData)
    left_ankle: TrackerData = field(default_factory=TrackerData)
    right_ankle: TrackerData = field(default_factory=TrackerData)
    
    # Optional extended tracking
    left_knee: Optional[TrackerData] = None
    right_knee: Optional[TrackerData] = None
    left_foot: Optional[TrackerData] = None
    right_foot: Optional[TrackerData] = None
    
    # Metadata
    timestamp: float = field(default_factory=time.time)
    frame_id: int = 0
    
    def get_valid_trackers(self, threshold: float = 0.3) -> dict[str, TrackerData]:
        """Return dictionary of valid trackers above confidence threshold."""
        trackers = {}
        for name in ['hip', 'left_ankle', 'right_ankle', 'left_knee', 'right_knee']:
            tracker = getattr(self, name)
            if tracker is not None and tracker.is_valid(threshold):
                trackers[name] = tracker
        return trackers


@dataclass
class RawPoseData:
    """
    Raw keypoints from pose estimation model.
    Using MoveNet keypoint indices.
    """
    # MoveNet keypoint indices for lower body
    KEYPOINT_NAMES = [
        'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
    ]
    
    # Lower body indices we care about
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16
    
    keypoints: list[Keypoint2D] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    
    def get_hip_center(self) -> Keypoint2D:
        """Calculate center point between left and right hip."""
        left = self.keypoints[self.LEFT_HIP]
        right = self.keypoints[self.RIGHT_HIP]
        return Keypoint2D(
            x=(left.x + right.x) / 2,
            y=(left.y + right.y) / 2,
            confidence=min(left.confidence, right.confidence)
        )
    
    def get_lower_body_keypoints(self) -> dict[str, Keypoint2D]:
        """Extract lower body keypoints relevant for VRChat FBT."""
        return {
            'left_hip': self.keypoints[self.LEFT_HIP],
            'right_hip': self.keypoints[self.RIGHT_HIP],
            'left_knee': self.keypoints[self.LEFT_KNEE],
            'right_knee': self.keypoints[self.RIGHT_KNEE],
            'left_ankle': self.keypoints[self.LEFT_ANKLE],
            'right_ankle': self.keypoints[self.RIGHT_ANKLE],
            'hip_center': self.get_hip_center()
        }
