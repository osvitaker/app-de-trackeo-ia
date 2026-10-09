"""
Camera capture module with async frame buffering.
Supports USB cameras, virtual webcams (Iriun, DroidCam), and IP cameras.
"""
import cv2
import numpy as np
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class CameraConfig:
    """Camera configuration settings."""
    device_id: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    buffer_size: int = 3


class CameraCapture:
    """
    Async camera capture with circular buffer.
    Runs capture in separate thread to avoid blocking the main pipeline.
    """
    
    def __init__(self, config: CameraConfig):
        self.config = config
        self.cap: Optional[cv2.VideoCapture] = None
        self.buffer: deque = deque(maxlen=config.buffer_size)
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        self.last_frame_time = 0.0
        self.fps_actual = 0.0
        
    def start(self) -> bool:
        """Initialize camera and start capture thread."""
        # Try different backends for Windows compatibility
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        
        for backend in backends:
            self.cap = cv2.VideoCapture(self.config.device_id, backend)
            if self.cap.isOpened():
                break
                
        if not self.cap or not self.cap.isOpened():
            print(f"[ERROR] Could not open camera {self.config.device_id}")
            return False
            
        # Configure camera
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency
        
        # Get actual resolution
        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] Camera initialized: {actual_w}x{actual_h}")
        
        # Start capture thread
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        
        return True
    
    def _capture_loop(self):
        """Background thread for continuous frame capture."""
        frame_count = 0
        fps_start = time.time()
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.001)
                continue
                
            timestamp = time.time()
            
            with self.lock:
                self.buffer.append((frame, timestamp))
                self.last_frame_time = timestamp
            
            # Calculate actual FPS
            frame_count += 1
            elapsed = timestamp - fps_start
            if elapsed >= 1.0:
                self.fps_actual = frame_count / elapsed
                frame_count = 0
                fps_start = timestamp
    
    def get_frame(self) -> Optional[tuple[np.ndarray, float]]:
        """
        Get the latest frame from buffer.
        Returns (frame, timestamp) or None if no frame available.
        """
        with self.lock:
            if len(self.buffer) == 0:
                return None
            # Return most recent frame
            return self.buffer[-1]
    
    def get_latency_ms(self) -> float:
        """Get capture latency in milliseconds."""
        if self.last_frame_time == 0:
            return 0.0
        return (time.time() - self.last_frame_time) * 1000
    
    def stop(self):
        """Stop capture thread and release camera."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
        print("[INFO] Camera stopped")
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, *args):
        self.stop()


def list_cameras(max_cameras: int = 5) -> list[int]:
    """List available camera device IDs."""
    available = []
    for i in range(max_cameras):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            available.append(i)
            cap.release()
    return available


if __name__ == "__main__":
    # Test camera capture
    print("Available cameras:", list_cameras())
    
    config = CameraConfig(device_id=0)
    with CameraCapture(config) as cam:
        print("Press 'q' to quit")
        for _ in range(300):  # 10 seconds at 30fps
            result = cam.get_frame()
            if result:
                frame, ts = result
                cv2.imshow("Camera Test", frame)
                print(f"\rFPS: {cam.fps_actual:.1f}, Latency: {cam.get_latency_ms():.1f}ms", end="")
            if cv2.waitKey(33) & 0xFF == ord('q'):
                break
        cv2.destroyAllWindows()
