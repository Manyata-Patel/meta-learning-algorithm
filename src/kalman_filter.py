import numpy as np

class KalmanFilter:
    def __init__(self, A, H, Q, R):
        self.A = np.array(A, dtype=np.float32)
        self.H = np.array(H, dtype=np.float32)
        self.Q = np.array(Q, dtype=np.float32)
        self.R = np.array(R, dtype=np.float32)
        
        self.x = np.zeros(self.A.shape[0], dtype=np.float32)
        self.P = np.eye(self.A.shape[0], dtype=np.float32)

    def predict(self):
        # Predict state
        self.x = self.A @ self.x
        # Predict covariance: P = A*P*A^T + Q
        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.x

    def update(self, z):
        # Innovation covariance: S = H*P*H^T + R
        S = self.H @ self.P @ self.H.T + self.R
        # Kalman gain: K = P*H^T*inv(S)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        # Update state: x = x + K*(z - H*x)
        self.x = self.x + K @ (z - self.H @ self.x)
        # Update covariance: P = (I - K*H)*P
        I = np.eye(self.A.shape[0], dtype=np.float32)
        self.P = (I - K @ self.H) @ self.P
        return self.x
