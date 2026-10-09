"""
OSC output sender for VRChat integration.
Sends skeleton data via OSC protocol to VRChat's tracker endpoints.
"""
import time
from dataclasses import dataclass
from typing import Optional
import sys
from pathlib import Path

try:
    from pythonosc import udp_client
    from pythonosc.osc_bundle_builder import OscBundleBuilder
    from pythonosc.osc_message_builder import OscMessageBuilder
    OSC_AVAILABLE = True
except ImportError:
    OSC_AVAILABLE = False
    print("[WARNING] python-osc not installed. Run: pip install python-osc")

sys.path.append(str(Path(__file__).parent.parent))
from models import TrackerData, SkeletonFrame


@dataclass
class OSCConfig:
    """OSC output configuration."""
    ip: str = "127.0.0.1"
    port: int = 9000
    enabled: bool = True


class VRChatOSCSender:
    """
    Sends skeleton tracking data to VRChat via OSC.
    
    VRChat OSC Tracker format:
    /tracking/trackers/{index}/position -> x, y, z
    /tracking/trackers/{index}/rotation -> x, y, z (euler) or quaternion
    
    Tracker indices for FBT:
    - 1: Hip
    - 2: Left Foot
    - 3: Right Foot
    - 4: Chest (heart area)
    - 5: Left Toe
    - 6: Right Toe
    """
    
    # VRChat tracker indices
    TRACKER_HIP = 1
    TRACKER_LEFT_FOOT = 2
    TRACKER_RIGHT_FOOT = 3
    TRACKER_CHEST = 4
    TRACKER_LEFT_TOE = 5
    TRACKER_RIGHT_TOE = 6
    
    def __init__(self, config: OSCConfig = None):
        self.config = config or OSCConfig()
        self.client: Optional[udp_client.SimpleUDPClient] = None
        self.messages_sent = 0
        self.last_send_time = 0.0
        
    def connect(self) -> bool:
        """Initialize OSC client."""
        if not OSC_AVAILABLE:
            print("[ERROR] python-osc not available")
            return False
            
        if not self.config.enabled:
            print("[INFO] OSC output disabled")
            return True
            
        try:
            self.client = udp_client.SimpleUDPClient(self.config.ip, self.config.port)
            print(f"[INFO] OSC client connected to {self.config.ip}:{self.config.port}")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to create OSC client: {e}")
            return False
    
    def send_skeleton(self, skeleton: SkeletonFrame, extended_trackers: dict = None):
        """
        Send full skeleton data to VRChat.
        extended_trackers: dict with optional 'chest', 'left_toe', 'right_toe' TrackerData
        """
        if not self.client or not self.config.enabled:
            return
            
        # Send hip tracker
        self._send_tracker(self.TRACKER_HIP, skeleton.hip)
        
        # Send foot trackers
        self._send_tracker(self.TRACKER_LEFT_FOOT, skeleton.left_ankle)
        self._send_tracker(self.TRACKER_RIGHT_FOOT, skeleton.right_ankle)
        
        tracker_count = 3
        
        # Send extended trackers if provided
        if extended_trackers:
            if 'chest' in extended_trackers:
                self._send_tracker(self.TRACKER_CHEST, extended_trackers['chest'])
                tracker_count += 1
            if 'left_toe' in extended_trackers:
                self._send_tracker(self.TRACKER_LEFT_TOE, extended_trackers['left_toe'])
                tracker_count += 1
            if 'right_toe' in extended_trackers:
                self._send_tracker(self.TRACKER_RIGHT_TOE, extended_trackers['right_toe'])
                tracker_count += 1
        
        self.messages_sent += tracker_count
        self.last_send_time = time.time()
    
    def _send_tracker(self, index: int, tracker: TrackerData):
        """Send single tracker position and rotation using VRChat's named format."""
        if self.client is None or tracker is None:
            return
        
        # Map index to VRChat OSC address format
        address_map = {
            1: 'hip',
            2: 'feet/left',
            3: 'feet/right',
            4: 'chest',
            5: 'feet/left',
            6: 'feet/right',
        }
        
        tracker_name = address_map.get(index, f'{index}')
        
        # Send position (x, y, z floats)
        pos_address = f"/tracking/trackers/{tracker_name}/position"
        pos = [float(tracker.position[0]), float(tracker.position[1]), float(tracker.position[2])]
        self.client.send_message(pos_address, pos)
        
        # Send rotation (euler angles in degrees)
        rot = tracker.rotation
        if len(rot) == 4:  # quaternion (w, x, y, z)
            euler = self._quaternion_to_euler(rot)
        else:
            euler = rot
            
        rot_address = f"/tracking/trackers/{tracker_name}/rotation"
        self.client.send_message(rot_address, [float(euler[0]), float(euler[1]), float(euler[2])])
    
    def _quaternion_to_euler(self, q: tuple[float, float, float, float]) -> tuple[float, float, float]:
        """
        Convert quaternion (w, x, y, z) to euler angles (x, y, z) in degrees.
        """
        import math
        
        w, x, y, z = q
        
        # Roll (x-axis rotation)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)
        
        # Pitch (y-axis rotation)
        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = math.copysign(math.pi / 2, sinp)
        else:
            pitch = math.asin(sinp)
        
        # Yaw (z-axis rotation)
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        
        # Convert to degrees
        return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))
    
    def send_calibration_trigger(self):
        """Send calibration trigger to VRChat."""
        if self.client:
            self.client.send_message("/tracking/calibrate", 1)
            print("[INFO] Calibration trigger sent")
    
    def disconnect(self):
        """Cleanup OSC client."""
        self.client = None
        print("[INFO] OSC client disconnected")
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, *args):
        self.disconnect()


class MockOSCSender:
    """Mock OSC sender for testing without network."""
    
    def __init__(self, config: OSCConfig = None):
        self.config = config or OSCConfig()
        self.messages_sent = 0
        self.last_skeleton: Optional[SkeletonFrame] = None
        
    def connect(self) -> bool:
        print("[INFO] Mock OSC sender initialized")
        return True
    
    def send_skeleton(self, skeleton: SkeletonFrame):
        self.last_skeleton = skeleton
        self.messages_sent += 3
        
    def send_calibration_trigger(self):
        print("[MOCK] Calibration trigger sent")
        
    def disconnect(self):
        pass
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, *args):
        self.disconnect()


def create_osc_sender(config: OSCConfig = None, use_mock: bool = False):
    """Factory function to create OSC sender."""
    if use_mock or not OSC_AVAILABLE:
        return MockOSCSender(config)
    return VRChatOSCSender(config)


if __name__ == "__main__":
    # Test OSC sender
    config = OSCConfig(ip="127.0.0.1", port=9000)
    
    with create_osc_sender(config, use_mock=True) as sender:
        # Create test skeleton
        test_skeleton = SkeletonFrame(
            hip=TrackerData(position=(0.0, 1.0, 0.0), confidence=0.9),
            left_ankle=TrackerData(position=(-0.15, 0.1, 0.0), confidence=0.85),
            right_ankle=TrackerData(position=(0.15, 0.1, 0.0), confidence=0.88),
        )
        
        for i in range(10):
            sender.send_skeleton(test_skeleton)
            print(f"Sent frame {i}, total messages: {sender.messages_sent}")
            time.sleep(0.033)
    
    print("Test complete!")
