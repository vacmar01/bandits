class Bandit:
    def __init__(self, arms, policy):
        self.arms = arms
        self.n_arms = len(arms)
        self.policy = policy
        self.reward = 0

    def run(self, n_steps=1000):
        for i in range(n_steps):
            self._single_step()

    def _single_step(self):
            arm_idx = self.policy.choose()
            reward = self.arms[arm_idx].pull()
            self.policy.update(arm_idx, reward)
            self.reward += reward
