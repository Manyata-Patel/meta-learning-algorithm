import numpy as np
from src.utils import log


class RadiationEnv:
    def __init__(self, damage_rate = 0.05, repair_threshhold = 0.7):
        self.damage_rate = damage_rate
        self.repair_threshhold = repair_threshhold
        self.system_integrity = 1.0  #system will start at 100% functionality to mimic perfect post-takeoff conditions

    def apply_radiation(self):
        damage = np.random.normal(self.damage_rate, 0.01)
        self.system_integrity = max(0, self.system_integrity - damage)
        log(f"Radiation has hit (SEU occured). Integrity = {self.system_integrity:.2f}")

    def repair(self, amount):
        self.system_integrity = min(1.0, self.system_integrity + amount)
        log(f"Repair applied. Integrity = {self.system_integrity:.2f}")
    
    def run_simulation(self, agent, steps = 10):
        for step in range(steps):
            self.apply_radiation()
            repair_signal = agent.detect_and_repair(self.system_integrity)
            if repair_signal:
                self.repair(repair_signal)

