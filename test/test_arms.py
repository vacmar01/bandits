import pytest 

from bandits.arms import BernoulliArm

def test_bernoulli():
    arm = BernoulliArm(p=0.5)
    assert type(arm.pull()) == int
    arm = BernoulliArm(1)
    assert arm.pull() == 1
    arm = BernoulliArm(0)
    assert arm.pull() == 0

def test_bernoulli_p():
    with pytest.raises(ValueError):
        arm = BernoulliArm(1.2)
