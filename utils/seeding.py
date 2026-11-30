"""Global seeding helpers. Every experiment derives its RNGs from these functions."""
import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def make_rng(seed: int, stream: int = 0) -> np.random.Generator:
    """Independent generator for a (seed, stream) pair, e.g. stream 0 = clean data, 1 = poison."""
    return np.random.default_rng([seed, stream])
