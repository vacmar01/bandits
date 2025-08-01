class Bandit:
    def __init__(self, arms, policy):
        self.arms = arms
        self.n_arms = len(arms)
        self.policy = policy
        self.arm_stats = [{"count": 0, "mean": 0.0, "reward": 0}] * self.n_arms

    def run(self, n_steps=1000):
        for i in range(n_steps):
            self._single_step()

    def _single_step(self):
            arm_idx = self.policy.choose(self.arm_stats)
            reward = self.arms[arm_idx].pull()
            count = self.arm_stats[arm_idx]["count"] + 1
            arm_reward = self.arm_stats[arm_idx]["reward"] + reward
            arm_mean = arm_reward / count
            self.arm_stats[arm_idx] = {"count": count, "reward": arm_reward, "mean": arm_mean}

    def rewards(self):
        return [s["reward"] for s in self.arm_stats]
