import numpy as np


class AnomalyDetector:

    def __init__(

        self,
        window_size=10,
        threshold=2.5
    ):

        self.window_size = window_size
        self.threshold = threshold

        self.history = []

    def update(

        self,
        error
    ):

        self.history.append(error)

        if len(self.history) > self.window_size:
            self.history.pop(0)

    def anomaly_score(self):

        if len(self.history) < 3:
            return 0.0

        mean = np.mean(self.history)

        std = np.std(self.history)

        if std < 1e-6:
            return 0.0

        latest = self.history[-1]

        return abs(latest - mean) / std

    def is_anomalous(self):

        return (
            self.anomaly_score()
            > self.threshold
        )