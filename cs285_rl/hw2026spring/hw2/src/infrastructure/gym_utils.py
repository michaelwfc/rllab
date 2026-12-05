import gym
import numpy as np


"""

The Box bounds are not identical to the termination thresholds.

For example:
- Observation-space cart position bounds: approximately \([-4.8,4.8]\).
- Actual termination threshold for cart position: approximately \(\pm 2.4\) meters.
- Observation-space pole-angle bounds: approximately \(\pm 0.418\) radians.
- Actual termination threshold for pole angle: approximately \(\pm 0.2095\) radians (12 degrees)

The larger observation bounds are primarily numerical bounds used to describe the observation space. 
Do not confuse them with the conditions under which an episode terminates.


"""

env = gym.make("CartPole-v0")

obs = env.reset()

# The observation space is a continuous Box space with shape (4,).
# - Cart position | meters
# - Cart velocity | meters/second
# - Pole angle | radians
# - Pole angular velocity | radians/second
# Box(
#     low  = [-4.8, -inf, -0.418, -inf],
#     high = [ 4.8,  inf,  0.418,  inf],
#     shape = (4,),
#     dtype = float32
# )
print("Observation space:", env.observation_space)

# The agent receives this vector and uses it as input to its policy network.
# obs = np.array([
#     0.013,
#     -0.025,
#     0.041,
#     0.018
# ], dtype=np.float32)
print("Initial observation:", obs)

# Action space: Discrete(2)
# - Push cart left	\(-10\) N
# - Push cart right	\(+10\) N
print("Action space:", env.action_space)



for t in range(100):
    action = env.action_space.sample()

    obs, reward, done, info = env.step(action)

    print(
        f"Step: {t + 1}, "
        f"Action: {action}, "
        f"Observation: {obs}, "
        f"Reward: {reward}, "
        f"Done: {done}"
    )

    if done:
        break

env.close()