"""
Occlusion resolver for handling hidden/low-confidence joints.
Uses mirror strategy, temporal prediction, and biomechanical constraints.
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from models import TrackerData, SkeletonFrame, Keypoint2D
from processing.filters import PositionPredictor


@dataclass
class OcclusionConfig:
    """Configuration for occlusion resolver."""
    confidence_threshold: float = 0.3
    max_occluded_frames: int = 5
    blend_factor: float = 0.7  # How much to trust prediction vs last known


class JointPredictor:
    """Predictor for a single joint with occlusion tracking."""
    
    def __init__(self, config: OcclusionConfig):
        self.config = config
        self.predictor = PositionPredictor()
        self.occluded_frames = 0
        self.last_valid_position: Optional[np.ndarray] = None
        self.last_valid_confidence: float = 0.0
        
    def update(self, position: np.ndarray, confidence: float, t: float) -> np.ndarray:
        """
        Update joint position, handling occlusion.
        
        Returns:
            Best estimate of current position
        """
        if confidence >= self.config.confidence_threshold:
            # Good observation, update predictor
            self.predictor.update(position, confidence, t)
            self.last_valid_position = position.copy()
            self.last_valid_confidence = confidence
            self.occluded_frames = 0
            return position
        else:
            # Occluded, use prediction
            self.occluded_frames += 1
            
            if self.occluded_frames > self.config.max_occluded_frames:
                # Too long occluded, return last known with degraded confidence
                if self.last_valid_position is not None:
                    return self.last_valid_position
                return position
            
            # Predict position
            predicted = self.predictor.predict(t)
            
            # Blend prediction with observation based on confidence
            if self.last_valid_position is not None:
                alpha = self.config.blend_factor
                blended = alpha * predicted + (1 - alpha) * self.last_valid_position
                return blended
            
            return predicted
    
    def get_occlusion_status(self) -> tuple[bool, int]:
        """Return (is_occluded, frames_occluded)."""
        return (self.occluded_frames > 0, self.occluded_frames)
    
    def reset(self):
        self.predictor.reset()
        self.occluded_frames = 0
        self.last_valid_position = None


class OcclusionResolver:
    """
    Resolves occlusions for lower body tracking.
    Uses multiple strategies:
    1. Mirror strategy for ankles (infer from visible ankle)
    2. Temporal prediction (Kalman filter)
    3. Biomechanical constraints
    """
    
    def __init__(self, config: OcclusionConfig = None):
        self.config = config or OcclusionConfig()
        
        # Predictors for each joint
        self.predictors = {
            'hip': JointPredictor(self.config),
            'left_knee': JointPredictor(self.config),
            'right_knee': JointPredictor(self.config),
            'left_ankle': JointPredictor(self.config),
            'right_ankle': JointPredictor(self.config),
        }
        
    def resolve(self, skeleton: SkeletonFrame, t: float) -> SkeletonFrame:
        """
        Resolve occlusions in skeleton frame.
        Updates positions for low-confidence joints.
        """
        # Update hip
        hip_pos = np.array(skeleton.hip.position)
        hip_resolved = self.predictors['hip'].update(
            hip_pos, skeleton.hip.confidence, t
        )
        
        # Resolve ankles with mirror strategy
        left_ankle = self._resolve_ankle(
            skeleton.left_ankle, skeleton.right_ankle,
            skeleton.hip, 'left_ankle', t
        )
        right_ankle = self._resolve_ankle(
            skeleton.right_ankle, skeleton.left_ankle,
            skeleton.hip, 'right_ankle', t
        )
        
        # Resolve knees if present
        left_knee = self._resolve_knee(skeleton.left_knee, 'left_knee', t) if skeleton.left_knee else None
        right_knee = self._resolve_knee(skeleton.right_knee, 'right_knee', t) if skeleton.right_knee else None
        
        # Create resolved skeleton
        return SkeletonFrame(
            hip=TrackerData(
                position=tuple(hip_resolved),
                rotation=skeleton.hip.rotation,
                confidence=max(skeleton.hip.confidence, 0.3) if self.predictors['hip'].occluded_frames == 0 else 0.3,
                timestamp=t
            ),
            left_ankle=left_ankle,
            right_ankle=right_ankle,
            left_knee=left_knee,
            right_knee=right_knee,
            timestamp=t,
            frame_id=skeleton.frame_id
        )
    
    def _resolve_ankle(
        self,
        ankle: TrackerData,
        opposite_ankle: TrackerData,
        hip: TrackerData,
        joint_name: str,
        t: float
    ) -> TrackerData:
        """Resolve ankle position using mirror strategy if needed."""
        
        ankle_pos = np.array(ankle.position)
        
        if ankle.confidence >= self.config.confidence_threshold:
            # Good observation
            resolved_pos = self.predictors[joint_name].update(ankle_pos, ankle.confidence, t)
            return TrackerData(
                position=tuple(resolved_pos),
                rotation=ankle.rotation,
                confidence=ankle.confidence,
                timestamp=t
            )
        
        # Try mirror strategy if opposite ankle is visible
        if opposite_ankle.confidence >= self.config.confidence_threshold:
            mirrored = self._mirror_position(
                np.array(opposite_ankle.position),
                np.array(hip.position)
            )
            # Blend with prediction
            predicted = self.predictors[joint_name].predictor.predict(t)
            resolved_pos = 0.6 * mirrored + 0.4 * predicted
        else:
            # Both occluded, use prediction only
            resolved_pos = self.predictors[joint_name].update(ankle_pos, ankle.confidence, t)
        
        return TrackerData(
            position=tuple(resolved_pos),
            rotation=ankle.rotation,
            confidence=0.3,  # Reduced confidence for predicted positions
            timestamp=t
        )
    
    def _resolve_knee(
        self,
        knee: Optional[TrackerData],
        joint_name: str,
        t: float
    ) -> Optional[TrackerData]:
        """Resolve knee position."""
        if knee is None:
            return None
            
        knee_pos = np.array(knee.position)
        resolved_pos = self.predictors[joint_name].update(knee_pos, knee.confidence, t)
        
        return TrackerData(
            position=tuple(resolved_pos),
            rotation=knee.rotation,
            confidence=max(knee.confidence, 0.3) if self.predictors[joint_name].occluded_frames == 0 else 0.3,
            timestamp=t
        )
    
    def _mirror_position(self, position: np.ndarray, hip_center: np.ndarray) -> np.ndarray:
        """Mirror a position across the hip center (X-axis flip)."""
        mirrored = position.copy()
        mirrored[0] = 2 * hip_center[0] - position[0]  # Mirror X
        return mirrored
    
    def get_occlusion_status(self) -> dict[str, tuple[bool, int]]:
        """Get occlusion status for all joints."""
        return {name: pred.get_occlusion_status() for name, pred in self.predictors.items()}
    
    def reset(self):
        """Reset all predictors."""
        for predictor in self.predictors.values():
            predictor.reset()


class BiomechanicalValidator:
    """
    Validates and corrects skeleton poses based on biomechanical constraints.
    Ensures physically plausible joint positions.
    """
    
    # Average bone lengths in meters (can be calibrated per user)
    THIGH_LENGTH = 0.45
    SHIN_LENGTH = 0.43
    HIP_WIDTH = 0.25
    TOLERANCE = 0.20  # 20% tolerance
    
    def validate(self, skeleton: SkeletonFrame) -> SkeletonFrame:
        """
        Validate and correct skeleton based on biomechanical constraints.
        """
        hip_pos = np.array(skeleton.hip.position)
        
        # Validate and correct ankles
        left_ankle = self._constrain_limb(
            hip_pos,
            np.array(skeleton.left_ankle.position),
            self.THIGH_LENGTH + self.SHIN_LENGTH,
            skeleton.left_ankle
        )
        
        right_ankle = self._constrain_limb(
            hip_pos,
            np.array(skeleton.right_ankle.position),
            self.THIGH_LENGTH + self.SHIN_LENGTH,
            skeleton.right_ankle
        )
        
        return SkeletonFrame(
            hip=skeleton.hip,
            left_ankle=left_ankle,
            right_ankle=right_ankle,
            left_knee=skeleton.left_knee,
            right_knee=skeleton.right_knee,
            timestamp=skeleton.timestamp,
            frame_id=skeleton.frame_id
        )
    
    def _constrain_limb(
        self,
        origin: np.ndarray,
        endpoint: np.ndarray,
        max_length: float,
        original_data: TrackerData
    ) -> TrackerData:
        """Constrain limb length to biomechanically valid range."""
        direction = endpoint - origin
        distance = np.linalg.norm(direction)
        
        max_valid = max_length * (1 + self.TOLERANCE)
        min_valid = max_length * (1 - self.TOLERANCE) * 0.5  # Allow some crouch
        
        if distance > max_valid:
            # Too long, constrain
            direction_normalized = direction / distance
            constrained = origin + direction_normalized * max_valid
            return TrackerData(
                position=tuple(constrained),
                rotation=original_data.rotation,
                confidence=original_data.confidence * 0.8,  # Reduce confidence
                timestamp=original_data.timestamp
            )
        elif distance < min_valid and distance > 0:
            # Too short (probably error), constrain
            direction_normalized = direction / distance
            constrained = origin + direction_normalized * min_valid
            return TrackerData(
                position=tuple(constrained),
                rotation=original_data.rotation,
                confidence=original_data.confidence * 0.8,
                timestamp=original_data.timestamp
            )
        
        return original_data
    
    def calibrate(self, standing_skeleton: SkeletonFrame):
        """
        Calibrate bone lengths from a T-pose or standing pose.
        Call this once when user is standing straight.
        """
        hip_pos = np.array(standing_skeleton.hip.position)
        
        # Estimate leg length from hip to ankle
        left_ankle = np.array(standing_skeleton.left_ankle.position)
        right_ankle = np.array(standing_skeleton.right_ankle.position)
        
        left_leg = np.linalg.norm(left_ankle - hip_pos)
        right_leg = np.linalg.norm(right_ankle - hip_pos)
        
        avg_leg = (left_leg + right_leg) / 2
        
        # Approximate thigh and shin lengths (roughly 50/50 split)
        self.THIGH_LENGTH = avg_leg * 0.5
        self.SHIN_LENGTH = avg_leg * 0.5
        
        # Hip width
        self.HIP_WIDTH = np.linalg.norm(left_ankle - right_ankle) * 0.3
        
        print(f"[INFO] Calibrated: thigh={self.THIGH_LENGTH:.2f}m, shin={self.SHIN_LENGTH:.2f}m")
