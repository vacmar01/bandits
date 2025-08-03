import pytest
from bandits.policies import EpsilonGreedy, ThompsonSampling

def test_epsilon_greedy_first_try():
    # arrange
    eg = EpsilonGreedy(n_arms=4)
    # act
    choice = eg.choose()
    # assert
    assert choice in list(range(4))


def test_epsilon_greedy():
    # arrange
    eg = EpsilonGreedy(n_arms=4, epsilon=0)
    eg.state = [
        {"reward": 0, "count": 0, "mean": 0.0},
        {"reward": 5, "count": 10, "mean": 0.5},
        {"reward": 0, "count": 0, "mean": 0.0},
        {"reward": 0, "count": 0, "mean": 0.0}
    ]
    # act
    choice = eg.choose()
    # assert
    assert choice == 1

def test_epsilon_greedy_wrong_epsilon():
    with pytest.raises(ValueError):
        arm = EpsilonGreedy(n_arms=10, epsilon=1.1)

def test_thompson():
    ts = ThompsonSampling(n_arms=4)
    # act
    choice = ts.choose()
    # assert
    assert choice in list(range(4))
