"""
VMC (Virtual Motion Capture) protocol sender for SlimeVR integration.
VMC uses OSC format with specific addresses for bone/tracker positions.
"""
import time
from dataclasses import dataclass
from typing import Optional, Dict, Tuple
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
class VMCConfig:
    """VMC output configuration."""
    ip: str = "127.0.0.1"
    port: int = 39539  # Default VMC port, SlimeVR uses 39540 for receive
    enabled: bool = True


class VMCSender:
    """
    Sends tracking data to SlimeVR via VMC protocol.
    
    VMC Protocol format:
    /VMC/Ext/Tra/Pos (tracker) -> name, px, py, pz, qx, qy, qz, qw
    /VMC/Ext/Bone/Pos (bone) -> name, px, py, pz, qx, qy, qz, qw
    """
    
    def __init__(self, config: VMCConfig = None):
        self.config = config or VMCConfig()
        self.client: Optional[udp_client.SimpleUDPClient] = None
        self.messages_sent = 0
        
    def connect(self) -> bool:
        """Initialize VMC client."""
        if not OSC_AVAILABLE:
            print("[ERROR] python-osc not available")
            return False
            
        if not self.config.enabled:
            print("[INFO] VMC output disabled")
            return True
            
        try:
            self.client = udp_client.SimpleUDPClient(self.config.ip, self.config.port)
            print(f"[INFO] VMC client connected to {self.config.ip}:{self.config.port}")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to create VMC client: {e}")
            return False
    
    def send_skeleton(self, skeleton: SkeletonFrame, extended_trackers: dict = None):
        """Send skeleton data via VMC protocol."""
        if not self.client or not self.config.enabled:
            return
        
        # Send available time for synchronization
        self.client.send_message("/VMC/Ext/OK", [1])
        self.client.send_message("/VMC/Ext/T", [time.time()])
        
        # Send trackers as VMC tracker positions
        # VMC format: /VMC/Ext/Tra/Pos name px py pz qx qy qz qw
        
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
                self._send_tracker("leftToes", extended_trackers['left_toe'])
            if 'right_toe' in extended_trackers:
                self._send_tracker("rightToes", extended_trackers['right_toe'])
            # Knees
            if 'left_knee' in extended_trackers:
                self._send_tracker("leftLowerLeg", extended_trackers['left_knee'])
            if 'right_knee' in extended_trackers:
                self._send_tracker("rightLowerLeg", extended_trackers['right_knee'])
            # Elbows
            if 'left_elbow' in extended_trackers:
                self._send_tracker("leftLowerArm", extended_trackers['left_elbow'])
            if 'right_elbow' in extended_trackers:
                self._send_tracker("rightLowerArm", extended_trackers['right_elbow'])
        
        # Debug: log every 30 frames
        if self.messages_sent % 30 == 0:
            tracker_list = ['hip', 'leftFoot', 'rightFoot']
            if extended_trackers:
                tracker_list.extend(extended_trackers.keys())
            print(f"[VMC] Sending {len(tracker_list)} trackers: {', '.join(tracker_list)}")
        
        self.messages_sent += 1
    
    def _send_tracker(self, name: str, tracker: TrackerData):
        """Send single tracker in VMC format."""
        if self.client is None or tracker is None:
            return
        
        pos = tracker.position
        rot = tracker.rotation
        
        # Ensure rotation is quaternion (qx, qy, qz, qw)
        if len(rot) == 4:
            qw, qx, qy, qz = rot  # Our format is (w, x, y, z)
        else:
            # Euler to quaternion conversion (simplified)
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
        
        # VMC Tracker position format
        self.client.send_message("/VMC/Ext/Tra/Pos", [
            name,
            float(pos[0]), float(pos[1]), float(pos[2]),
            float(qx), float(qy), float(qz), float(qw)
        ])
    
    def send_calibration_trigger(self):
        """Send calibration signal."""
        if self.client:
            self.client.send_message("/VMC/Ext/Set/Calib/Ready", [])
            print("[INFO] VMC calibration trigger sent")
    
    def disconnect(self):
        """Cleanup client."""
        self.client = None
        print("[INFO] VMC client disconnected")


class SlimeVRSender:
    """
    Combined sender that sends to both VRChat OSC and SlimeVR VMC.
    """
    
    def __init__(self, osc_port: int = 9000, vmc_port: int = 39539):
        self.osc_port = osc_port
        self.vmc_port = vmc_port
        self.osc_client: Optional[udp_client.SimpleUDPClient] = None
        self.vmc_client: Optional[udp_client.SimpleUDPClient] = None
        self.messages_sent = 0
        
    def connect(self) -> bool:
        """Initialize both clients."""
        if not OSC_AVAILABLE:
            return False
            
        try:
            # OSC for VRChat
            self.osc_client = udp_client.SimpleUDPClient("127.0.0.1", self.osc_port)
            print(f"[INFO] OSC client → 127.0.0.1:{self.osc_port}")
            
            # VMC for SlimeVR
            self.vmc_client = udp_client.SimpleUDPClient("127.0.0.1", self.vmc_port)
            print(f"[INFO] VMC client → 127.0.0.1:{self.vmc_port}")
            
            return True
        except Exception as e:
            print(f"[ERROR] Failed to create clients: {e}")
            return False
    
    def send_skeleton(self, skeleton: SkeletonFrame, extended_trackers: dict = None):
        """Send to SlimeVR via VMC."""
        if not self.vmc_client:
            return
        
        # VMC sync messages
        self.vmc_client.send_message("/VMC/Ext/OK", [1])
        self.vmc_client.send_message("/VMC/Ext/T", [time.time()])
        
        # Send trackers
        trackers = [
            ("Hips", skeleton.hip),
            ("LeftFoot", skeleton.left_ankle),
            ("RightFoot", skeleton.right_ankle),
        ]
        
        if extended_trackers:
            if 'chest' in extended_trackers:
                trackers.append(("Chest", extended_trackers['chest']))
        
        for name, tracker in trackers:
            if tracker:
                pos = tracker.position
                rot = tracker.rotation
                qw, qx, qy, qz = (rot[0], rot[1], rot[2], rot[3]) if len(rot) == 4 else (1, 0, 0, 0)
                
                self.vmc_client.send_message("/VMC/Ext/Bone/Pos", [
                    name,
                    float(pos[0]), float(pos[1]), float(pos[2]),
                    float(qx), float(qy), float(qz), float(qw)
                ])
        
        self.messages_sent += 1
    
    def send_calibration_trigger(self):
        pass
        
    def disconnect(self):
        self.osc_client = None
        self.vmc_client = None
        print("[INFO] Senders disconnected")


if __name__ == "__main__":
    # Test VMC sender
    sender = VMCSender(VMCConfig(port=39539))
    
    if sender.connect():
        test_skeleton = SkeletonFrame(
            hip=TrackerData(position=(0.0, 1.0, 0.0), confidence=0.9),
            left_ankle=TrackerData(position=(-0.15, 0.1, 0.0), confidence=0.85),
            right_ankle=TrackerData(position=(0.15, 0.1, 0.0), confidence=0.88),
        )
        
        for i in range(30):
            sender.send_skeleton(test_skeleton)
            print(f"Sent VMC frame {i}")
            time.sleep(0.033)
        
        sender.disconnect()
