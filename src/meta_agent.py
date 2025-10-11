from src.utils import log

class MetaAgent:

    #periodic loop to moniter primary model's accuracy and start repair if accuracy below min. threshold
    def __init__(self, model, health_check_data, threshold = 0.95):
        self.model = model
        self.health_check_data = health_check_data
        self.threshold = threshold
        self.repairs_triggered = 0
    
    def moniter_and_repair(self, test_data):
        acc = self.model.evaluate(test_data)
        if acc < self.threshold:
            log(f"Accuracy dropped to {acc * 100: .2f}%, triggering self-healing.")
            self.model.fine_tune(self.health_check_data)
            self.repairs_triggered += 1
            log(f"Repair complete. Total repairs: {self.repairs_triggered}")
        else:
            log(f"Accuracy is sufficient ({acc*100:.2f}%), no repair needed.")





#stub code
# class MetaAgent:
#     def __init__(self, base_model):
#         self.model = base_model

#     def detect_and_repair(self, system_integrity):
#         """
#         Simple stub logic: repair if integrity drops below 0.9
#         Returns amount to repair or None.
#         """
#         if system_integrity < 0.9:
#             return 0.1  # repair by 10%
#         return None
