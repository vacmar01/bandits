```python
from bandits import BernoulliArm, EpsilonGreedy, ThompsonSampling, MultiArmedBandit

# Define the problem
arms = [
    BernoulliArm(0.3),  # Ad A: 30% CTR
    BernoulliArm(0.5),  # Ad B: 50% CTR
    BernoulliArm(0.4),  # Ad C: 40% CTR
]

# Pick a strategy
policy = ThompsonSampling()

# Create and run
bandit = MultiArmedBandit(arms, policy)
history = bandit.run(n_steps=1000)
print(f"Total reward: {sum(history.rewards)}")
print(f"Best arm selected {history.arm_counts[1]} times")
```
```




```
```
```
```
```
