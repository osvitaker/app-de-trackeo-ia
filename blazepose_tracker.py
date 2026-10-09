"""
BlazePose VR Tracker - Simple version with 3D world coordinates.
Uses BlazePose OpenVINO for real 3D tracking that works with VMT/SteamVR.
"""
import cv2
import time
import numpy as np
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from inference.blazepose_engine import BlazePoseEngine, BlazePoseConfig, PoseLandmark
from output.vmt_sender import VMTSender, VMTConfig
from models import TrackerData, SkeletonFrame

# Transformation based on ju1ce/Mediapipe-VR-Fullbody-Tracking
def blazepose_to_steamvr(landmarks_3d, calibration_offset=(0, 0, 0)):
    """
    Convert BlazePose 3D landmarks to SteamVR coordinates.
    
    BlazePose coordinates:
    - Origin at hip center
    - X: right is positive
    - Y: up is negative (inverted)
    - Z: toward camera is negative
    
    SteamVR coordinates:
    - Origin at floor center
    - X: right is positive  
    - Y: up is positive
    - Z: forward is positive
    
    Based on: pose3d[:,0] = -pose3d[:,0]; pose3d[:,1] = -pose3d[:,1]
    """
    def convert_landmark(lm):
        # Apply the same transform as Mediapipe-VR-Fullbody-Tracking
        x = -lm.x  # Flip X
        y = -lm.y  # Flip Y (now up is positive)
        z = lm.z   # Z stays same
        
        # Apply calibration offset
        x += calibration_offset[0]
        y += calibration_offset[1]
        z += calibration_offset[2]
        
        return (x, y, z)
    
    return convert_landmark


class BlazePoseTracker:
    def __init__(self):
        self.blazepose = None
        self.vmt = None
        self.calibration_offset = (0, 0, 0)
        self.is_calibrated = False
        self.floor_y = 0
        
    def initialize(self):
        """Initialize BlazePose and VMT."""
        print("=" * 50)
        print("BlazePose VR Tracker")
        print("=" * 50)
        
        # Initialize BlazePose
        print("\n[1/2] Initializing BlazePose...")
        config = BlazePoseConfig(model_type="full", device="GPU")
        self.blazepose = BlazePoseEngine(config)
        
        if not self.blazepose.initialize("models"):
            print("[ERROR] Failed to initialize BlazePose")
            return False
        
        # Initialize VMT
        print("\n[2/2] Initializing VMT sender...")
        self.vmt = VMTSender(VMTConfig(port=39570))
        if not self.vmt.connect():
            print("[ERROR] Failed to connect to VMT")
            return False
        
        print("\n[READY] System initialized!")
        print("Press 'C' to calibrate when standing in T-pose")
        print("Press 'Q' to quit")
        
        return True
    
    def calibrate(self, landmarks_3d):
        """Calibrate floor level and position offset."""
        # Get ankle positions to determine floor
        left_ankle = landmarks_3d[PoseLandmark.LEFT_ANKLE]
        right_ankle = landmarks_3d[PoseLandmark.RIGHT_ANKLE]
        
        # Floor is at the lowest ankle Y (inverted, so max value)
        self.floor_y = max(-left_ankle.y, -right_ankle.y)
        
        # Calibration offset: adjust Y so ankles are just above floor
        self.calibration_offset = (0, -self.floor_y + 0.05, 0)
        
        self.is_calibrated = True
        print(f"[CALIBRATED] Floor level set. Offset: {self.calibration_offset}")
    
    def process_frame(self, frame):
        """Process a frame and send tracking data to VMT."""
        result = self.blazepose.process_frame(frame)
        
        if result is None:
            return None, {}
        
        lm = result.landmarks_3d
        convert = blazepose_to_steamvr(lm, self.calibration_offset)
        
        # Create tracker data for VMT
        def make_tracker(landmark) -> TrackerData:
            pos = convert(landmark)
            return TrackerData(
                position=pos,
                rotation=(1.0, 0.0, 0.0, 0.0),  # Identity quaternion
                confidence=landmark.visibility
            )
        
        # Hip (center of left and right hip)
        hip_x = (lm[PoseLandmark.LEFT_HIP].x + lm[PoseLandmark.RIGHT_HIP].x) / 2
        hip_y = (lm[PoseLandmark.LEFT_HIP].y + lm[PoseLandmark.RIGHT_HIP].y) / 2
        hip_z = (lm[PoseLandmark.LEFT_HIP].z + lm[PoseLandmark.RIGHT_HIP].z) / 2
        
        from inference.blazepose_engine import Landmark3D
        hip_lm = Landmark3D(x=hip_x, y=hip_y, z=hip_z, visibility=1.0, presence=1.0)
        
        # Chest (center of shoulders)
        chest_x = (lm[PoseLandmark.LEFT_SHOULDER].x + lm[PoseLandmark.RIGHT_SHOULDER].x) / 2
        chest_y = (lm[PoseLandmark.LEFT_SHOULDER].y + lm[PoseLandmark.RIGHT_SHOULDER].y) / 2
        chest_z = (lm[PoseLandmark.LEFT_SHOULDER].z + lm[PoseLandmark.RIGHT_SHOULDER].z) / 2
        chest_lm = Landmark3D(x=chest_x, y=chest_y, z=chest_z, visibility=1.0, presence=1.0)
        
        # Create skeleton frame
        skeleton = SkeletonFrame(
            hip=make_tracker(hip_lm),
            left_ankle=make_tracker(lm[PoseLandmark.LEFT_ANKLE]),
            right_ankle=make_tracker(lm[PoseLandmark.RIGHT_ANKLE]),
            left_knee=make_tracker(lm[PoseLandmark.LEFT_KNEE]),
            right_knee=make_tracker(lm[PoseLandmark.RIGHT_KNEE]),
            timestamp=result.timestamp
        )
        
        # Extended trackers
        extended = {
            'chest': make_tracker(chest_lm),
            'left_elbow': make_tracker(lm[PoseLandmark.LEFT_ELBOW]),
            'right_elbow': make_tracker(lm[PoseLandmark.RIGHT_ELBOW]),
        }
        
        # Send to VMT
        self.vmt.send_skeleton(skeleton, extended)
        
        return result, extended
    
    def draw_preview(self, frame, result):
        """Draw skeleton preview on frame."""
        if result is None:
            return frame
        
        h, w = frame.shape[:2]
        lm = result.landmarks_3d
        
        # Draw landmarks
        for i, landmark in enumerate(lm[:33]):
            # Convert 3D to screen coordinates (rough approximation)
            x = int((0.5 - landmark.x * 0.5) * w)
            y = int((0.5 + landmark.y * 0.5) * h)
            
            # Color based on body part
            if i in [PoseLandmark.LEFT_HIP, PoseLandmark.RIGHT_HIP]:
                color = (0, 255, 255)  # Yellow - hip
            elif i in [PoseLandmark.LEFT_ANKLE, PoseLandmark.RIGHT_ANKLE]:
                color = (255, 0, 0)  # Blue - ankles
            elif i in [PoseLandmark.LEFT_KNEE, PoseLandmark.RIGHT_KNEE]:
                color = (0, 255, 0)  # Green - knees
            elif i in [PoseLandmark.LEFT_SHOULDER, PoseLandmark.RIGHT_SHOULDER]:
                color = (255, 0, 255)  # Magenta - shoulders
            else:
                color = (128, 128, 128)  # Gray - other
            
            cv2.circle(frame, (x, y), 5, color, -1)
        
        # Draw skeleton lines
        connections = [
            (PoseLandmark.LEFT_HIP, PoseLandmark.RIGHT_HIP),
            (PoseLandmark.LEFT_HIP, PoseLandmark.LEFT_KNEE),
            (PoseLandmark.LEFT_KNEE, PoseLandmark.LEFT_ANKLE),
            (PoseLandmark.RIGHT_HIP, PoseLandmark.RIGHT_KNEE),
            (PoseLandmark.RIGHT_KNEE, PoseLandmark.RIGHT_ANKLE),
            (PoseLandmark.LEFT_SHOULDER, PoseLandmark.RIGHT_SHOULDER),
            (PoseLandmark.LEFT_SHOULDER, PoseLandmark.LEFT_HIP),
            (PoseLandmark.RIGHT_SHOULDER, PoseLandmark.RIGHT_HIP),
        ]
        
        for start, end in connections:
            p1 = lm[start]
            p2 = lm[end]
            x1, y1 = int((0.5 - p1.x * 0.5) * w), int((0.5 + p1.y * 0.5) * h)
            x2, y2 = int((0.5 - p2.x * 0.5) * w), int((0.5 + p2.y * 0.5) * h)
            cv2.line(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        
        # Status text
        status = "CALIBRATED" if self.is_calibrated else "Press C to calibrate"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show hip position
        hip = self.vmt.active_trackers if hasattr(self.vmt, 'active_trackers') else set()
        cv2.putText(frame, f"Trackers: {len(hip)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        return frame
    
    def run(self):
        """Main loop."""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not cap.isOpened():
            print("[ERROR] Could not open camera")
            return
        
        print("\n[RUNNING] Tracking active...")
        
        frame_count = 0
        start_time = time.time()
        current_result = None
        
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Process frame
            result, extended = self.process_frame(frame)
            if result:
                current_result = result
            
            # Draw preview
            preview = self.draw_preview(frame.copy(), current_result)
            
            # FPS counter
            frame_count += 1
            elapsed = time.time() - start_time
            if elapsed > 0:
                fps = frame_count / elapsed
                cv2.putText(preview, f"FPS: {fps:.1f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow("BlazePose VR Tracker", preview)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c') and current_result:
                self.calibrate(current_result.landmarks_3d)
        
        cap.release()
        cv2.destroyAllWindows()
        self.vmt.disconnect()
        print("\n[DONE] Tracking stopped.")


def main():
    tracker = BlazePoseTracker()
    
    if tracker.initialize():
        tracker.run()
    else:
        print("[ERROR] Failed to initialize tracker")


if __name__ == "__main__":
    main()
