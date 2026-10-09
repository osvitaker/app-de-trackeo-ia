"""
VMT (Virtual Motion Tracker) protocol sender.
VMT uses OSC with specific format for SteamVR virtual trackers.

VMT Protocol:
/VMT/Room/Unity index enable timeoffset x y z qx qy qz qw
  - index: tracker index (0-57)
  - enable: 1=on, 0=off
  - timeoffset: usually 0
  - x,y,z: position in meters (Unity coordinate system)
  - qx,qy,qz,qw: rotation quaternion
"""
import time
from dataclasses import dataclass
from typing import Optional, Dict
import sys
from pathlib import Path

try:
    from pythonosc import udp_client
    OSC_AVAILABLE = True
except ImportError:
    OSC_AVAILABLE = False
    print("[WARNING] python-osc not installed. Run: pip install python-osc")

sys.path.append(str(Path(__file__).parent.parent))
from models import TrackerData, SkeletonFrame


@dataclass  
class VMTConfig:
    """VMT output configuration."""
    ip: str = "127.0.0.1"
    port: int = 39570  # VMT default port
    enabled: bool = True


class VMTSender:
    """
    Sends tracking data to VMT Driver for SteamVR.
    
    VMT creates virtual trackers directly in SteamVR.
    Each tracker has an index (0-57) that maps to a virtual device.
    """
    
    # Tracker index mapping for VMT
    TRACKER_INDICES = {
        "hip": 0,
        "leftFoot": 1,
        "rightFoot": 2,
        "chest": 3,
        "leftKnee": 4,
        "rightKnee": 5,
        "leftElbow": 6,
        "rightElbow": 7,
        "leftToe": 8,
        "rightToe": 9,
    }
    
    def __init__(self, config: VMTConfig = None):
        self.config = config or VMTConfig()
        self.client: Optional[udp_client.SimpleUDPClient] = None
        self.messages_sent = 0
        self.active_trackers = set()
        
    def connect(self) -> bool:
        """Initialize VMT client."""
        if not OSC_AVAILABLE:
            print("[ERROR] python-osc not available")
            return False
            
        if not self.config.enabled:
            print("[INFO] VMT output disabled")
            return True
            
        try:
            self.client = udp_client.SimpleUDPClient(self.config.ip, self.config.port)
            print(f"[INFO] VMT client connected to {self.config.ip}:{self.config.port}")
            print("[INFO] VMT will create virtual trackers in SteamVR")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to create VMT client: {e}")
            return False
    
    def send_skeleton(self, skeleton: SkeletonFrame, extended_trackers: dict = None):
        """Send skeleton data via VMT protocol."""
        if not self.client or not self.config.enabled:
            return
        
        # Core trackers
        if skeleton.hip:
            self._send_tracker("hip", skeleton.hip)
        
        if skeleton.left_ankle:
            self._send_tracker("leftFoot", skeleton.left_ankle)
            
        if skeleton.right_ankle:
            self._send_tracker("rightFoot", skeleton.right_ankle)
        
        # Extended trackers
        if extended_trackers:
            if 'chest' in extended_trackers:
                self._send_tracker("chest", extended_trackers['chest'])
            if 'left_toe' in extended_trackers:
                self._send_tracker("leftToe", extended_trackers['left_toe'])
            if 'right_toe' in extended_trackers:
                self._send_tracker("rightToe", extended_trackers['right_toe'])
            if 'left_knee' in extended_trackers:
                self._send_tracker("leftKnee", extended_trackers['left_knee'])
            if 'right_knee' in extended_trackers:
                self._send_tracker("rightKnee", extended_trackers['right_knee'])
            if 'left_elbow' in extended_trackers:
                self._send_tracker("leftElbow", extended_trackers['left_elbow'])
            if 'right_elbow' in extended_trackers:
                self._send_tracker("rightElbow", extended_trackers['right_elbow'])
        
        # Debug log every 60 frames (~2 seconds at 30fps)
        if self.messages_sent % 60 == 0:
            print(f"[VMT] Sending {len(self.active_trackers)} trackers: {', '.join(sorted(self.active_trackers))}")
        
        self.messages_sent += 1
    
    def _send_tracker(self, name: str, tracker: TrackerData):
        """Send single tracker in VMT format."""
        if self.client is None or tracker is None:
            return
        
        index = self.TRACKER_INDICES.get(name, 0)
        self.active_trackers.add(name)
        
        pos = tracker.position
        rot = tracker.rotation
        
        # Ensure rotation is quaternion (qx, qy, qz, qw)
        if len(rot) == 4:
            qw, qx, qy, qz = rot  # Our format is (w, x, y, z)
        else:
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
        
        # VMT format: /VMT/Room/Unity index enable timeoffset x y z qx qy qz qw
        # Room mode: absolute position in playspace
        self.client.send_message("/VMT/Room/Unity", [
            index,           # tracker index
            1,               # enable (1=on)
            0.0,             # time offset
            float(pos[0]),   # x
            float(pos[1]),   # y
            float(pos[2]),   # z
            float(qx),       # qx
            float(qy),       # qy
            float(qz),       # qz
            float(qw)        # qw
        ])
    
    def disable_tracker(self, name: str):
        """Disable a specific tracker."""
        if self.client is None:
            return
            
        index = self.TRACKER_INDICES.get(name, 0)
        # Send with enable=0 to disable
        self.client.send_message("/VMT/Room/Unity", [
            index, 0, 0.0, 0, 0, 0, 0, 0, 0, 1
        ])
        self.active_trackers.discard(name)
    
    def send_calibration_trigger(self):
        """VMT doesn't have a calibration OSC command - calibrate via VMT Manager."""
        print("[INFO] Use VMT Manager to calibrate trackers")
    
    def disconnect(self):
        """Cleanup - disable all trackers."""
        if self.client:
            for name in list(self.active_trackers):
                self.disable_tracker(name)
        self.client = None
        print("[INFO] VMT client disconnected")


if __name__ == "__main__":
    # Test VMT sender
    sender = VMTSender(VMTConfig(port=39570))
    
    if sender.connect():
        test_skeleton = SkeletonFrame(
            hip=TrackerData(position=(0.0, 1.0, 0.0), confidence=0.9),
            left_ankle=TrackerData(position=(-0.15, 0.1, 0.0), confidence=0.85),
            right_ankle=TrackerData(position=(0.15, 0.1, 0.0), confidence=0.88),
        )
        
        print("Sending test data for 3 seconds...")
        for i in range(90):
            sender.send_skeleton(test_skeleton)
            time.sleep(0.033)
        
        sender.disconnect()
        print("Done! Check VMT Manager -> Input tab")
