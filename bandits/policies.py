from typing import List
import random
from abc import ABC, abstractmethod

class Policy(ABC):
    @abstractmethod
    def choose(self) -> int:
        pass

    @abstractmethod
    def update(self, arm_idx: int, reward: float) -> None:
        pass

class EpsilonGreedy:
    def __init__(self, n_arms: int, epsilon: float = 0.2):
        if type(epsilon) == int:
            epsilon = float(epsilon)
        if not type(epsilon) == float or epsilon > 1:
            raise ValueError(f"`epsilon` must be a float between 0 and 1 (currently: {epsilon})")
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.state = [{"count": 0, "mean": 0.0, "reward": 0}] * n_arms
    
    def choose(self):
        if sum([s["count"] for s in self.state]) == 0:
            return random.randint(0, self.n_arms - 1)
        if random.random() < self.epsilon:
            return random.randint(0, self.n_arms - 1)
        
        means = [s["mean"] for s in self.state]
        return means.index(max(means))

    def update(self, arm_idx, reward):
            count = self.state[arm_idx]["count"] + 1
            arm_reward = self.state[arm_idx]["reward"] + reward
            arm_mean = arm_reward / count
            self.state[arm_idx] = {"count": count, "reward": arm_reward, "mean": arm_mean}
