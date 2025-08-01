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

    policy = EpsilonGreedy(1)

    history = Bandit(arms, policy)

    history.run(1000)

    assert sum(history.rewards()) > 100
