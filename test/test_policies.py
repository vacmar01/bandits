import pytest
from bandits.policies import EpsilonGreedy 

def test_epsilon_greedy_first_try():
    # arrange
    arm_stats = [
        {"reward": 0, "count": 0, "mean": 0.0},
        {"reward": 0, "count": 0, "mean": 0.0},
        {"reward": 0, "count": 0, "mean": 0.0},
        {"reward": 0, "count": 0, "mean": 0.0}
    ]
    eg = EpsilonGreedy()
    # act
    choice = eg.choose(arm_stats)
    # assert
    assert choice in list(range(len(arm_stats)))


def test_epsilon_greedy():
    # arrange
    arm_stats = [
        {"reward": 0, "count": 0, "mean": 0.0},
        {"reward": 5, "count": 10, "mean": 0.5},
        {"reward": 0, "count": 0, "mean": 0.0},
        {"reward": 0, "count": 0, "mean": 0.0}
    ]
    eg = EpsilonGreedy(0)
    # act
    choice = eg.choose(arm_stats)
    # assert
    assert choice == 1

def test_epsilon_greedy_wrong_epsilon():
    with pytest.raises(ValueError):
        arm = EpsilonGreedy(1.1)
