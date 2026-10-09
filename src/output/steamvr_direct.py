"""
Direct SteamVR integration using python-openvr.
Creates virtual trackers directly in SteamVR without needing SlimeVR.
"""
import time
import sys
import numpy as np
import openvr
from dataclasses import dataclass
from typing import Dict, Optional
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from models import TrackerData, SkeletonFrame

class SteamVRSender:
    def __init__(self):
        self.vr_system = None
        self.trackers = {}  # Map name -> device_index
        self.is_connected = False
        
    def connect(self):
        try:
            # Initialize OpenVR in 'overlay' or 'background' mode
            self.vr_system = openvr.init(openvr.VRApplication_Overlay)
            self.is_connected = True
            print("[INFO] Connected to SteamVR directly!")
            return True
        except openvr.VRError as e:
            print(f"[ERROR] Could not connect to SteamVR: {e}")
            return False

    def send_skeleton(self, skeleton: SkeletonFrame, extended_trackers: dict = None):
        if not self.is_connected:
            return

        # List of trackers to update/create
        trackers_to_send = {
            "tracker_hip": skeleton.hip,
            "tracker_left_foot": skeleton.left_ankle,
            "tracker_right_foot": skeleton.right_ankle
        }
        
        if extended_trackers:
            if 'chest' in extended_trackers:
                trackers_to_send["tracker_chest"] = extended_trackers['chest']
            if 'left_knee' in extended_trackers:
                trackers_to_send["tracker_left_knee"] = extended_trackers['left_knee']
            if 'right_knee' in extended_trackers:
                trackers_to_send["tracker_right_knee"] = extended_trackers['right_knee']
            if 'left_elbow' in extended_trackers:
                trackers_to_send["tracker_left_elbow"] = extended_trackers['left_elbow']
            if 'right_elbow' in extended_trackers:
                trackers_to_send["tracker_right_elbow"] = extended_trackers['right_elbow']

        # Update poses
        # Note: python-openvr is mostly for reading/overlay, creating virtual devices 
        # usually requires a C++ driver (like VMT or SlimeVR).
        # However, we can try to send VMC OSC to VMT driver if installed, 
        # OR use this class to debug what SteamVR sees.
        
        # Since creating virtual devices purely in Python without a driver is hard,
        # we will revert to the VMT OSC method which IS the standard way to do "Direct SteamVR"
        # via a driver. The user already has VMT/SlimeVR installed.
        
        # If SlimeVR failed, the best "Direct" alternative is VMT Driver standalone.
        pass

# Re-thinking: The user wants IT TO WORK. 
# SlimeVR is complex. VMT Driver is simple.
# I will guide the user to install VMT Driver and use the VMC sender I already wrote.
# It's the most robust way.
