"""
VR Body Tracking System - Main Entry Point
Full-body tracking for VRChat using OpenVINO on Intel Arc GPU.
"""
import sys
import time
import yaml
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from models import SkeletonFrame
from capture.camera_capture import CameraCapture, CameraConfig
from inference.inference_engine import (
    PoseInferenceEngine, MockInferenceEngine, InferenceConfig, create_inference_engine
)
from processing.skeleton_processor import SkeletonProcessor, ProcessorConfig
from processing.filters import OneEuroFilterConfig
from processing.occlusion import OcclusionConfig
from output.osc_sender import VRChatOSCSender, OSCConfig, create_osc_sender
from output.vmt_sender import VMTSender, VMTConfig
from output.vr_converter import SimpleVRConverter


@dataclass
class AppConfig:
    """Main application configuration."""
    camera: CameraConfig
    inference: InferenceConfig
    processing: ProcessorConfig
    osc: OSCConfig
    use_mock_inference: bool = False
    show_preview: bool = True
    target_fps: int = 30


def load_config(config_path: str = "config.yaml") -> AppConfig:
    """Load configuration from YAML file."""
    config_file = Path(__file__).parent.parent / config_path
    
    if config_file.exists():
        with open(config_file, 'r') as f:
            cfg = yaml.safe_load(f)
    else:
        print(f"[WARNING] Config file not found: {config_file}, using defaults")
        cfg = {}
    
    # Camera config
    cam_cfg = cfg.get('camera', {})
    camera = CameraConfig(
        device_id=cam_cfg.get('device_id', 0),
        width=cam_cfg.get('width', 640),
        height=cam_cfg.get('height', 480),
        fps=cam_cfg.get('fps', 30)
    )
    
    # Inference config
    inf_cfg = cfg.get('inference', {})
    inference = InferenceConfig(
        model_path=inf_cfg.get('model_path', 'models/movenet_thunder_fp16.xml'),
        device=inf_cfg.get('device', 'GPU'),
        precision=inf_cfg.get('precision', 'FP16')
    )
    
    # Processing config
    proc_cfg = cfg.get('processing', {})
    smooth_cfg = proc_cfg.get('smoothing', {})
    
    processing = ProcessorConfig(
        confidence_threshold=proc_cfg.get('confidence_threshold', 0.3),
        smoothing=OneEuroFilterConfig(
            min_cutoff=smooth_cfg.get('min_cutoff', 1.0),
            beta=smooth_cfg.get('beta', 0.007),
            d_cutoff=smooth_cfg.get('d_cutoff', 1.0)
        ),
        occlusion=OcclusionConfig(
            confidence_threshold=proc_cfg.get('confidence_threshold', 0.3),
            max_occluded_frames=proc_cfg.get('prediction', {}).get('max_frames', 5)
        )
    )
    
    # OSC config
    osc_cfg = cfg.get('output', {}).get('osc', {})
    osc = OSCConfig(
        enabled=osc_cfg.get('enabled', True),
        ip=osc_cfg.get('ip', '127.0.0.1'),
        port=osc_cfg.get('port', 9000)
    )
    
    return AppConfig(
        camera=camera,
        inference=inference,
        processing=processing,
        osc=osc,
        use_mock_inference=not Path(inference.model_path).exists(),
        show_preview=True,
        target_fps=camera.fps
    )


class BodyTracker:
    """
    Main body tracking application.
    Orchestrates camera → inference → processing → output pipeline.
    """
    
    def __init__(self, config: AppConfig):
        self.config = config
        self.camera: Optional[CameraCapture] = None
        self.inference = None
        self.processor: Optional[SkeletonProcessor] = None
        self.osc_sender = None
        self.vr_converter: Optional[SimpleVRConverter] = None
        
        # Performance metrics
        self.frame_count = 0
        self.start_time = 0.0
        self.last_frame_time = 0.0
        self.timing = {
            'capture': 0.0,
            'inference': 0.0,
            'processing': 0.0,
            'output': 0.0,
            'total': 0.0
        }
        
        # State
        self.running = False
        self.calibrated = False
        
    def initialize(self) -> bool:
        """Initialize all components."""
        print("=" * 50)
        print("VR Body Tracking System v0.1.0")
        print("=" * 50)
        
        # Initialize camera
        print("\n[1/4] Initializing camera...")
        self.camera = CameraCapture(self.config.camera)
        if not self.camera.start():
            return False
        
        # Initialize inference engine
        print("\n[2/4] Initializing inference engine...")
        self.inference = create_inference_engine(
            self.config.inference, 
            use_mock=self.config.use_mock_inference
        )
        if not self.inference.initialize():
            return False
        
        # Initialize processor
        print("\n[3/4] Initializing skeleton processor...")
        self.processor = SkeletonProcessor(self.config.processing)
        self.vr_converter = SimpleVRConverter()
        
        # Initialize OSC output
        print("\n[4/4] Initializing OSC output...")
        self.osc_sender = create_osc_sender(
            self.config.osc,
            use_mock=not self.config.osc.enabled
        )
        if not self.osc_sender.connect():
            print("[WARNING] OSC connection failed, continuing without output")
        
        # Initialize VMT output for VMT Driver
        print("\n[5/5] Initializing VMT output for SteamVR...")
        self.vmt_sender = VMTSender(VMTConfig(port=39570))  # VMT Driver Port
        if not self.vmt_sender.connect():
            print("[WARNING] VMT connection failed")
        
        print("\n" + "=" * 50)
        print("Initialization complete!")
        print("=" * 50)
        
        return True
    
    def run(self):
        """Main tracking loop."""
        import cv2
        
        self.running = True
        self.start_time = time.time()
        target_frame_time = 1.0 / self.config.target_fps
        
        print("\n[INFO] Starting tracking loop...")
        print("[INFO] Press 'c' to calibrate, 'q' to quit")
        
        try:
            while self.running:
                loop_start = time.time()
                
                # 1. Capture frame
                t0 = time.time()
                result = self.camera.get_frame()
                if result is None:
                    time.sleep(0.001)
                    continue
                frame, frame_time = result
                self.timing['capture'] = (time.time() - t0) * 1000
                
                # 2. Run inference
                t0 = time.time()
                raw_pose = self.inference.infer(frame)
                self.timing['inference'] = (time.time() - t0) * 1000
                
                if raw_pose is None:
                    continue
                
                # 3. Process skeleton
                t0 = time.time()
                skeleton = self.processor.process(raw_pose)
                skeleton = self.vr_converter.transform_skeleton(skeleton)
                
                # Calculate extended trackers (chest and toes)
                extended_trackers = self._calculate_extended_trackers(raw_pose, skeleton)
                
                self.timing['processing'] = (time.time() - t0) * 1000
                
                # 4. Send output
                t0 = time.time()
                self.osc_sender.send_skeleton(skeleton, extended_trackers)
                self.vmt_sender.send_skeleton(skeleton, extended_trackers)  # To VMT/SteamVR
                self.timing['output'] = (time.time() - t0) * 1000
                
                # Calculate total time
                self.timing['total'] = (time.time() - loop_start) * 1000
                
                # Update frame counter
                self.frame_count += 1
                
                # Show preview
                if self.config.show_preview:
                    preview = self._draw_preview(frame, raw_pose, skeleton)
                    cv2.imshow("VR Body Tracker", preview)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        self.running = False
                    elif key == ord('c'):
                        self._calibrate(raw_pose)
                
                # Maintain target FPS
                elapsed = time.time() - loop_start
                if elapsed < target_frame_time:
                    time.sleep(target_frame_time - elapsed)
                    
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user")
        finally:
            self.shutdown()
    
    def _calculate_extended_trackers(self, raw_pose, skeleton) -> dict:
        """Calculate extended tracker positions for chest, knees, elbows, toes."""
        from models import TrackerData
        import numpy as np
        
        extended = {}
        kps = raw_pose.keypoints if raw_pose else []
        
        if len(kps) < 17:
            return extended
        
        # Estimate body scale from hip width
        hip_width = abs(kps[11].x - kps[12].x) if kps[11].confidence > 0.2 and kps[12].confidence > 0.2 else 0.15
        body_scale = max(hip_width * 2.5, 0.3)
        
        # Calculate Z depth based on body size
        base_distance = 1.5
        depth_from_size = (0.15 / max(hip_width, 0.05)) - 1.0
        z_depth = base_distance + depth_from_size * 0.5
        
        def kp_to_room(kp):
            """Convert keypoint to room/playspace coordinates."""
            x = (kp.x - 0.5) * body_scale * 2.0
            y = (1.0 - kp.y) * 1.7 + 0.05  # Height from floor
            z = z_depth
            return (x, y, z)
        
        # Chest tracker - between shoulders
        if kps[5].confidence > 0.2 and kps[6].confidence > 0.2:
            chest_x = (kps[5].x + kps[6].x) / 2
            chest_y = (kps[5].y + kps[6].y) / 2 + 0.05
            chest_pos = (
                (chest_x - 0.5) * body_scale * 2.0,
                (1.0 - chest_y) * 1.7 + 0.05,
                z_depth
            )
            extended['chest'] = TrackerData(position=chest_pos, confidence=min(kps[5].confidence, kps[6].confidence))
        
        # Toe trackers - offset from ankles
        for ankle_idx, toe_name in [(15, 'left_toe'), (16, 'right_toe')]:
            if kps[ankle_idx].confidence > 0.2:
                ankle = kps[ankle_idx]
                ankle_room = kp_to_room(ankle)
                toe_pos = (ankle_room[0], ankle_room[1] - 0.05, z_depth + 0.1)  # Slightly forward
                extended[toe_name] = TrackerData(position=toe_pos, confidence=ankle.confidence * 0.8)
        
        # Knee trackers - use actual keypoint positions
        for knee_idx, knee_name in [(13, 'left_knee'), (14, 'right_knee')]:
            if kps[knee_idx].confidence > 0.1:
                knee = kps[knee_idx]
                knee_pos = kp_to_room(knee)
                extended[knee_name] = TrackerData(position=knee_pos, confidence=knee.confidence)
        
        # Elbow trackers - use actual keypoint positions
        for elbow_idx, elbow_name in [(7, 'left_elbow'), (8, 'right_elbow')]:
            if kps[elbow_idx].confidence > 0.1:
                elbow = kps[elbow_idx]
                elbow_pos = kp_to_room(elbow)
                extended[elbow_name] = TrackerData(position=elbow_pos, confidence=elbow.confidence)
        
        return extended
    
    def _draw_preview(self, frame, raw_pose, skeleton) -> 'np.ndarray':
        """Draw debug preview with skeleton visualization."""
        import cv2
        import numpy as np
        
        preview = frame.copy()
        h, w = preview.shape[:2]
        
        # Draw full skeleton from raw keypoints
        if raw_pose and raw_pose.keypoints:
            kps = raw_pose.keypoints
            
            # Full body connections
            connections = [
                # Torso
                (5, 6),   # shoulders
                (5, 11),  # left shoulder to left hip
                (6, 12),  # right shoulder to right hip
                (11, 12), # hips
                # Arms
                (5, 7), (7, 9),   # left arm
                (6, 8), (8, 10),  # right arm
                # Legs
                (11, 13), (13, 15),  # left leg
                (12, 14), (14, 16),  # right leg
            ]
            
            # Draw connections
            for i, j in connections:
                if i < len(kps) and j < len(kps):
                    kp1, kp2 = kps[i], kps[j]
                    if kp1.confidence > 0.2 and kp2.confidence > 0.2:
                        p1 = kp1.to_pixel(w, h)
                        p2 = kp2.to_pixel(w, h)
                        conf = min(kp1.confidence, kp2.confidence)
                        # Green for high confidence, red for low
                        color = (0, int(255 * conf), int(255 * (1-conf)))
                        cv2.line(preview, p1, p2, color, 3)
            
            # Draw keypoints
            for i, kp in enumerate(kps):
                if kp.confidence > 0.2:
                    px, py = kp.to_pixel(w, h)
                    
                    # Arm joints offset correction (move up slightly)
                    if i in [5, 6, 7, 8, 9, 10]:  # shoulders, elbows, wrists
                        arm_offset = int(h * 0.03)  # 3% up
                        py = max(py - arm_offset, 5)
                    
                    # Larger circles for feet (indices 15, 16)
                    if i in [15, 16]:  # ankles/feet
                        # Add offset to move from ankle down to foot (12% for actual foot position)
                        foot_offset = int(h * 0.12)  # 12% of image height lower
                        py_foot = min(py + foot_offset, h - 5)  # Don't go off screen
                        radius = 12
                        color = (255, 0, 255)  # Magenta for feet
                        cv2.circle(preview, (px, py_foot), radius, color, -1)
                        cv2.circle(preview, (px, py_foot), radius + 2, (255, 255, 255), 2)
                        label = "L FOOT" if i == 15 else "R FOOT"
                        cv2.putText(preview, label, (px - 25, py_foot - 15), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                    # Medium circles for hips (indices 11, 12)
                    elif i in [11, 12]:
                        radius = 10
                        color = (255, 255, 0)  # Cyan for hips
                        cv2.circle(preview, (px, py), radius, color, -1)
                    # Medium circles for knees (indices 13, 14)
                    elif i in [13, 14]:
                        radius = 8
                        color = (0, 255, 255)  # Yellow for knees
                        cv2.circle(preview, (px, py), radius, color, -1)
                    else:
                        # Small circles for other joints
                        radius = 5
                        color = (0, 255, 0) if kp.confidence > 0.5 else (0, 128, 255)
                        cv2.circle(preview, (px, py), radius, color, -1)
            
            # Draw virtual keypoints (belly button and heart)
            # Belly button = center of hips (average of left_hip and right_hip)
            if len(kps) > 12 and kps[11].confidence > 0.2 and kps[12].confidence > 0.2:
                belly_x = int((kps[11].x + kps[12].x) / 2 * w)
                belly_y = int((kps[11].y + kps[12].y) / 2 * h)
                cv2.circle(preview, (belly_x, belly_y), 10, (0, 165, 255), -1)  # Orange
                cv2.circle(preview, (belly_x, belly_y), 12, (255, 255, 255), 2)
                cv2.putText(preview, "BELLY", (belly_x - 20, belly_y - 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Heart = between left shoulder and center of chest (slightly left of center)
            if len(kps) > 12 and kps[5].confidence > 0.2 and kps[6].confidence > 0.2:
                # Center of shoulders
                chest_x = (kps[5].x + kps[6].x) / 2
                chest_y = (kps[5].y + kps[6].y) / 2
                # Heart is slightly left and below center of shoulders
                heart_x = int((chest_x * 0.6 + kps[5].x * 0.4) * w)  # Closer to left shoulder
                heart_y = int((chest_y + 0.05) * h)  # Slightly below shoulders
                cv2.circle(preview, (heart_x, heart_y), 10, (0, 0, 255), -1)  # Red for heart
                cv2.circle(preview, (heart_x, heart_y), 12, (255, 255, 255), 2)
                cv2.putText(preview, "HEART", (heart_x - 22, heart_y - 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Toe tips = projected forward from ankles
            # Calculate toe positions based on ankle and knee angles
            for ankle_idx, knee_idx, label in [(15, 13, "L TOE"), (16, 14, "R TOE")]:
                if len(kps) > ankle_idx and kps[ankle_idx].confidence > 0.2:
                    ankle = kps[ankle_idx]
                    ankle_px, ankle_py = ankle.to_pixel(w, h)
                    
                    # Foot offset (lower than ankle)
                    foot_offset = int(h * 0.05)
                    foot_y = min(ankle_py + foot_offset, h - 5)
                    
                    # Toe is forward from foot - estimate direction from knee to ankle
                    if kps[knee_idx].confidence > 0.2:
                        knee = kps[knee_idx]
                        knee_px, knee_py = knee.to_pixel(w, h)
                        
                        # Direction from knee to ankle (normalized)
                        dx = ankle_px - knee_px
                        dy = ankle_py - knee_py
                        length = max((dx**2 + dy**2)**0.5, 1)
                        
                        # Toe is 8% of image width forward in the direction of the leg
                        toe_offset = int(w * 0.08)
                        toe_x = ankle_px + int(dx / length * toe_offset * 0.3)
                        toe_y = foot_y + int(h * 0.02)  # Slightly lower than foot
                    else:
                        # If no knee, just put toe slightly forward
                        toe_x = ankle_px
                        toe_y = foot_y + int(h * 0.03)
                    
                    # Draw toe point
                    cv2.circle(preview, (toe_x, toe_y), 8, (255, 128, 0), -1)  # Orange
                    cv2.circle(preview, (toe_x, toe_y), 10, (255, 255, 255), 2)
                    cv2.putText(preview, label, (toe_x - 20, toe_y + 20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        
        # Draw timing info
        y = 30
        info_lines = [
            f"FPS: {self.frame_count / max(time.time() - self.start_time, 0.001):.1f}",
            f"Capture: {self.timing['capture']:.1f}ms",
            f"Inference: {self.timing['inference']:.1f}ms",
            f"Process: {self.timing['processing']:.1f}ms",
            f"Total: {self.timing['total']:.1f}ms",
        ]
        
        for line in info_lines:
            cv2.putText(preview, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y += 20
        
        # Draw calibration status
        status = "CALIBRATED" if self.calibrated else "Press 'C' to calibrate"
        cv2.putText(preview, status, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                    (0, 255, 0) if self.calibrated else (0, 255, 255), 2)
        
        return preview
    
    def _calibrate(self, raw_pose):
        """Perform calibration with current pose."""
        print("\n[INFO] Calibrating... Stand in T-pose")
        
        if raw_pose:
            self.processor.calibrate(raw_pose)
            self.osc_sender.send_calibration_trigger()
            self.calibrated = True
            print("[INFO] Calibration complete!")
        else:
            print("[ERROR] No pose detected for calibration")
    
    def shutdown(self):
        """Clean shutdown of all components."""
        import cv2
        
        print("\n[INFO] Shutting down...")
        self.running = False
        
        if self.camera:
            self.camera.stop()
        if self.osc_sender:
            self.osc_sender.disconnect()
        
        cv2.destroyAllWindows()
        
        # Print final stats
        elapsed = time.time() - self.start_time
        if elapsed > 0:
            print(f"\n[STATS] Processed {self.frame_count} frames in {elapsed:.1f}s")
            print(f"[STATS] Average FPS: {self.frame_count / elapsed:.1f}")
            print(f"[STATS] Average latency: {sum(self.timing.values()) / max(len(self.timing), 1):.1f}ms")


def main():
    """Application entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="VR Body Tracking System")
    parser.add_argument('--config', default='config.yaml', help='Path to config file')
    parser.add_argument('--mock', action='store_true', help='Use mock inference (no model)')
    parser.add_argument('--no-preview', action='store_true', help='Disable preview window')
    parser.add_argument('--camera', type=int, default=None, help='Camera device ID')
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Apply command line overrides
    if args.mock:
        config.use_mock_inference = True
    if args.no_preview:
        config.show_preview = False
    if args.camera is not None:
        config.camera.device_id = args.camera
    
    # Create and run tracker
    tracker = BodyTracker(config)
    
    if tracker.initialize():
        tracker.run()
    else:
        print("[ERROR] Failed to initialize tracker")
        sys.exit(1)


if __name__ == "__main__":
    main()
