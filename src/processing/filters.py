"""
Temporal filters for skeleton smoothing.
Implements One-Euro Filter and Kalman Filter for prediction.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import time


@dataclass
class OneEuroFilterConfig:
    """Configuration for One-Euro Filter."""
    min_cutoff: float = 1.0  # Minimum cutoff frequency
    beta: float = 0.007      # Speed coefficient (higher = more responsive)
    d_cutoff: float = 1.0    # Derivative cutoff frequency


class LowPassFilter:
    """Simple exponential low-pass filter."""
    
    def __init__(self):
        self.y_prev: Optional[float] = None
        self.initialized = False
        
    def filter(self, x: float, alpha: float) -> float:
        if not self.initialized:
            self.y_prev = x
            self.initialized = True
            return x
        
        y = alpha * x + (1 - alpha) * self.y_prev
        self.y_prev = y
        return y
    
    def reset(self):
        self.y_prev = None
        self.initialized = False


class OneEuroFilter:
    """
    One-Euro Filter for adaptive smoothing.
    Balances smoothing (low jitter) with responsiveness (low latency).
    
    Reference: https://cristal.univ-lille.fr/~casiez/1euro/
    """
    
    def __init__(self, config: OneEuroFilterConfig = None):
        self.config = config or OneEuroFilterConfig()
        self.x_filter = LowPassFilter()
        self.dx_filter = LowPassFilter()
        self.t_prev: Optional[float] = None
        self.x_prev: Optional[float] = None
        
    def _alpha(self, cutoff: float, dt: float) -> float:
        """Calculate smoothing factor from cutoff frequency."""
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)
    
    def filter(self, x: float, t: float) -> float:
        """
        Filter a single value.
        
        Args:
            x: Current value
            t: Current timestamp
            
        Returns:
            Filtered value
        """
        if self.t_prev is None:
            self.t_prev = t
            self.x_prev = x
            return x
        
        dt = t - self.t_prev
        if dt <= 0:
            dt = 1.0 / 30.0  # Assume 30 FPS
            
        # Estimate derivative
        dx = (x - self.x_prev) / dt
        edx = self.dx_filter.filter(dx, self._alpha(self.config.d_cutoff, dt))
        
        # Adaptive cutoff based on speed
        cutoff = self.config.min_cutoff + self.config.beta * abs(edx)
        
        # Filter the value
        filtered = self.x_filter.filter(x, self._alpha(cutoff, dt))
        
        self.t_prev = t
        self.x_prev = x
        
        return filtered
    
    def reset(self):
        """Reset filter state."""
        self.x_filter.reset()
        self.dx_filter.reset()
        self.t_prev = None
        self.x_prev = None


class OneEuroFilter3D:
    """One-Euro Filter for 3D coordinates."""
    
    def __init__(self, config: OneEuroFilterConfig = None):
        self.filters = [
            OneEuroFilter(config),
            OneEuroFilter(config),
            OneEuroFilter(config)
        ]
        
    def filter(self, pos: tuple[float, float, float], t: float) -> tuple[float, float, float]:
        """Filter a 3D position."""
        return tuple(f.filter(p, t) for f, p in zip(self.filters, pos))
    
    def reset(self):
        for f in self.filters:
            f.reset()


@dataclass
class KalmanState:
    """State for position + velocity Kalman filter."""
    x: np.ndarray = field(default_factory=lambda: np.zeros(6))  # [x, y, z, vx, vy, vz]
    P: np.ndarray = field(default_factory=lambda: np.eye(6) * 1000)  # Covariance


class PositionPredictor:
    """
    Kalman filter for position prediction during occlusions.
    State: [x, y, z, vx, vy, vz] (position + velocity)
    """
    
    def __init__(self, process_noise: float = 0.1, measurement_noise: float = 0.5):
        self.state = KalmanState()
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.last_time: Optional[float] = None
        self.initialized = False
        
        # Measurement matrix (we only observe position)
        self.H = np.zeros((3, 6))
        self.H[0, 0] = 1
        self.H[1, 1] = 1
        self.H[2, 2] = 1
        
    def _get_transition_matrix(self, dt: float) -> np.ndarray:
        """Get state transition matrix for time step dt."""
        F = np.eye(6)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        return F
    
    def _get_process_noise(self, dt: float) -> np.ndarray:
        """Get process noise covariance for time step dt."""
        q = self.process_noise
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        
        Q = np.array([
            [dt4/4, 0, 0, dt3/2, 0, 0],
            [0, dt4/4, 0, 0, dt3/2, 0],
            [0, 0, dt4/4, 0, 0, dt3/2],
            [dt3/2, 0, 0, dt2, 0, 0],
            [0, dt3/2, 0, 0, dt2, 0],
            [0, 0, dt3/2, 0, 0, dt2]
        ]) * q
        
        return Q
    
    def predict(self, t: float) -> np.ndarray:
        """
        Predict position at time t without observation.
        Returns predicted [x, y, z].
        """
        if not self.initialized:
            return np.zeros(3)
            
        dt = t - self.last_time if self.last_time else 1.0/30.0
        dt = max(dt, 0.001)  # Prevent division by zero
        
        F = self._get_transition_matrix(dt)
        Q = self._get_process_noise(dt)
        
        # Predict state
        self.state.x = F @ self.state.x
        self.state.P = F @ self.state.P @ F.T + Q
        
        self.last_time = t
        
        return self.state.x[:3].copy()
    
    def update(self, observation: np.ndarray, confidence: float, t: float):
        """
        Update state with new observation.
        
        Args:
            observation: [x, y, z] position
            confidence: 0-1 confidence score (affects measurement noise)
            t: timestamp
        """
        if not self.initialized:
            self.state.x[:3] = observation
            self.initialized = True
            self.last_time = t
            return
        
        # First predict to current time
        self.predict(t)
        
        # Measurement noise scaled by confidence
        R = np.eye(3) * self.measurement_noise / max(confidence, 0.1)
        
        # Kalman gain
        S = self.H @ self.state.P @ self.H.T + R
        K = self.state.P @ self.H.T @ np.linalg.inv(S)
        
        # Update state
        y = observation - self.H @ self.state.x
        self.state.x = self.state.x + K @ y
        self.state.P = (np.eye(6) - K @ self.H) @ self.state.P
        
        self.last_time = t
    
    def get_velocity(self) -> np.ndarray:
        """Get current velocity estimate."""
        return self.state.x[3:6].copy()
    
    def reset(self):
        """Reset filter state."""
        self.state = KalmanState()
        self.initialized = False
        self.last_time = None


if __name__ == "__main__":
    # Test One-Euro Filter
    print("Testing One-Euro Filter...")
    config = OneEuroFilterConfig(min_cutoff=1.0, beta=0.007)
    filter_1d = OneEuroFilter(config)
    
    # Simulate noisy signal
    t_values = np.linspace(0, 2, 60)  # 2 seconds at 30 fps
    raw_values = np.sin(t_values * 2) + np.random.randn(len(t_values)) * 0.1
    
    filtered_values = []
    for t, x in zip(t_values, raw_values):
        filtered = filter_1d.filter(x, t)
        filtered_values.append(filtered)
    
    print(f"  Raw std: {np.std(raw_values):.3f}")
    print(f"  Filtered std: {np.std(filtered_values):.3f}")
    
    # Test Kalman predictor
    print("\nTesting Kalman Predictor...")
    predictor = PositionPredictor()
    
    # Simulate moving point
    positions = [(i * 0.1, 0.5, 0.0) for i in range(10)]
    
    for i, pos in enumerate(positions):
        t = i / 30.0
        predictor.update(np.array(pos), confidence=0.9, t=t)
        
    # Predict future positions
    print("  Predictions after occlusion:")
    for i in range(5):
        t = (10 + i) / 30.0
        predicted = predictor.predict(t)
        print(f"    t={t:.2f}: pos=({predicted[0]:.2f}, {predicted[1]:.2f}, {predicted[2]:.2f})")
