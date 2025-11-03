from typing import Any, Dict
import random
import numpy as np
import torch
import json
import os

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(obj: Dict[str, Any], path: str):
    os.makedirs(os.path.dirname(path), exist_ok = True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent = 2)