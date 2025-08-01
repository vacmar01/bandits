from typing import List
import random

class EpsilonGreedy:
    def __init__(self, epsilon=0.2):
        if type(epsilon) == int:
            epsilon = float(epsilon)
        if not type(epsilon) == float or epsilon > 1:
            raise ValueError(f"`epsilon` must be a float between 0 and 1 (currently: {epsilon})")
        self.epsilon = epsilon
    
    def choose(self, arm_stats: List[dict]):
        n_arms = len(arm_stats)

        if sum([s["count"] for s in arm_stats]) == 0:
            return random.randint(0, n_arms - 1)
        if random.random() < self.epsilon:
            return random.randint(0, n_arms - 1)
        
        means = [s["mean"] for s in arm_stats]
        return means.index(max(means))
