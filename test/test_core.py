from bandits.arms import BernoulliArm
from bandits.policies import EpsilonGreedy
from bandits.core import Bandit

def test_bandits():
    arms = [
        BernoulliArm(0.3),
        BernoulliArm(0.5),
        BernoulliArm(0.2),
        BernoulliArm(0.1)
    ]

    policy = EpsilonGreedy(n_arms=len(arms), epsilon=1)

    history = Bandit(arms, policy)

    history.run(1000)

    assert history.reward > 100, f"reward is: {history.reward}"
