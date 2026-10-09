"""
Simple test script to debug VMT tracking.
Sends raw keypoint positions directly to VMT.
"""
import cv2
import time
import numpy as np
from pythonosc import udp_client

# OpenVINO inference
import openvino as ov

def main():
    print("=== VMT Direct Test ===")
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Initialize model
    core = ov.Core()
    model = core.read_model("models/movenet_thunder_fp16.xml")
    compiled = core.compile_model(model, "GPU")
    input_layer = compiled.input(0)
    output_layer = compiled.output(0)
    
    # Initialize VMT client
    vmt = udp_client.SimpleUDPClient("127.0.0.1", 39570)
    print("[OK] Connected to VMT on port 39570")
    
    print("\n[INFO] Stand in front of camera. Press 'q' to quit.")
    print("[INFO] Watch the console to see if values change when you move.\n")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Preprocess
        input_image = cv2.resize(frame, (256, 256))
        input_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
        input_tensor = np.expand_dims(input_image, 0).astype(np.float32) / 255.0
        
        # Run inference
        result = compiled([input_tensor])[output_layer]
        keypoints = result[0, 0]  # Shape: [17, 3] - y, x, confidence
        
        # Get key body parts (MoveNet format: y, x, conf)
        hip_l = keypoints[11]  # left hip
        hip_r = keypoints[12]  # right hip
        knee_l = keypoints[13]  # left knee
        knee_r = keypoints[14]  # right knee
        ankle_l = keypoints[15]  # left ankle
        ankle_r = keypoints[16]  # right ankle
        
        # Calculate hip center
        hip_x = (hip_l[1] + hip_r[1]) / 2
        hip_y = (hip_l[0] + hip_r[0]) / 2
        
        # Calculate body scale from hip width
        hip_width = abs(hip_l[1] - hip_r[1])
        scale = max(hip_width * 3.0, 0.3)
        
        # Convert to VR coordinates (simplified)
        # X: left-right, Y: height, Z: fixed
        def to_vr(kp_y, kp_x, conf):
            if conf < 0.2:
                return None
            x = (kp_x - 0.5) * scale  # Left-right
            y = (1.0 - kp_y) * 1.8    # Height from floor
            z = 1.0                    # Fixed depth
            return (x, y, z)
        
        # Calculate positions
        hip_pos = to_vr(hip_y, hip_x, min(hip_l[2], hip_r[2]))
        left_foot = to_vr(ankle_l[0], ankle_l[1], ankle_l[2])
        right_foot = to_vr(ankle_r[0], ankle_r[1], ankle_r[2])
        left_knee_pos = to_vr(knee_l[0], knee_l[1], knee_l[2])
        right_knee_pos = to_vr(knee_r[0], knee_r[1], knee_r[2])
        
        # Send to VMT
        def send_vmt(index, pos):
            if pos:
                vmt.send_message("/VMT/Room/Unity", [
                    index, 1, 0.0,
                    float(pos[0]), float(pos[1]), float(pos[2]),
                    0.0, 0.0, 0.0, 1.0
                ])
        
        send_vmt(0, hip_pos)        # Hip
        send_vmt(1, left_foot)      # Left foot
        send_vmt(2, right_foot)     # Right foot
        send_vmt(4, left_knee_pos)  # Left knee
        send_vmt(5, right_knee_pos) # Right knee
        
        # Debug output every 30 frames
        frame_count += 1
        if frame_count % 30 == 0 and hip_pos:
            print(f"Hip: X={hip_pos[0]:.2f}, Y={hip_pos[1]:.2f} | "
                  f"LKnee Y={left_knee_pos[1]:.2f if left_knee_pos else 0:.2f} | "
                  f"LFoot Y={left_foot[1]:.2f if left_foot else 0:.2f}")
        
        # Draw preview
        h, w = frame.shape[:2]
        for i, kp in enumerate(keypoints):
            if kp[2] > 0.2:
                px, py = int(kp[1] * w), int(kp[0] * h)
                color = (0, 255, 0) if i in [11, 12, 13, 14, 15, 16] else (128, 128, 128)
                cv2.circle(frame, (px, py), 5, color, -1)
        
        cv2.imshow("VMT Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Done.")

if __name__ == "__main__":
    main()
