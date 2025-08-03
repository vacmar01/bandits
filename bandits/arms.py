import random
from abc import ABC, abstractmethod


class Arm(ABC):
    @abstractmethod
    def pull(self):
        pass

class BernoulliArm(Arm):
    def __init__(self, p: float):
        if type(p) == int:
            p = float(p)
        if not type(p) == float or p > 1:
            raise ValueError(f"`p` must be a float between 0 and 1 (currently: {p})")
        self.p = p

    def pull(self):
        return 1 if random.random() < self.p else 0

