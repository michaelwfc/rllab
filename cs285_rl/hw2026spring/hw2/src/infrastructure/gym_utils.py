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


# python - <<'PY'
# import gym
# import inspect
# import gym.envs.box2d.lunar_lander as ll

# print("Gym version:", gym.__version__)  # Gym version: 0.25.2
# print(inspect.getsource(ll.LunarLander.step))
# PY
# def step(self, action):
#       assert self.lander is not None

#       # Update wind
#       assert self.lander is not None, "You forgot to call reset()"
#       if self.enable_wind and not (
#           self.legs[0].ground_contact or self.legs[1].ground_contact
#       ):
#           # the function used for wind is tanh(sin(2 k x) + sin(pi k x)),
#           # which is proven to never be periodic, k = 0.01
#           wind_mag = (
#               math.tanh(
#                   math.sin(0.02 * self.wind_idx)
#                   + (math.sin(math.pi * 0.01 * self.wind_idx))
#               )
#               * self.wind_power
#           )
#           self.wind_idx += 1
#           self.lander.ApplyForceToCenter(
#               (wind_mag, 0.0),
#               True,
#           )

#           # the function used for torque is tanh(sin(2 k x) + sin(pi k x)),
#           # which is proven to never be periodic, k = 0.01
#           torque_mag = math.tanh(
#               math.sin(0.02 * self.torque_idx)
#               + (math.sin(math.pi * 0.01 * self.torque_idx))
#           ) * (self.turbulence_power)
#           self.torque_idx += 1
#           self.lander.ApplyTorque(
#               (torque_mag),
#               True,
#           )

#       if self.continuous:
#           action = np.clip(action, -1, +1).astype(np.float32)
#       else:
#           assert self.action_space.contains(
#               action
#           ), f"{action!r} ({type(action)}) invalid "

#       # Engines
#       tip = (math.sin(self.lander.angle), math.cos(self.lander.angle))
#       side = (-tip[1], tip[0])
#       dispersion = [self.np_random.uniform(-1.0, +1.0) / SCALE for _ in range(2)]

#       m_power = 0.0
#       if (self.continuous and action[0] > 0.0) or (
#           not self.continuous and action == 2
#       ):
#           # Main engine
#           if self.continuous:
#               m_power = (np.clip(action[0], 0.0, 1.0) + 1.0) * 0.5  # 0.5..1.0
#               assert m_power >= 0.5 and m_power <= 1.0
#           else:
#               m_power = 1.0
#           # 4 is move a bit downwards, +-2 for randomness
#           ox = tip[0] * (4 / SCALE + 2 * dispersion[0]) + side[0] * dispersion[1]
#           oy = -tip[1] * (4 / SCALE + 2 * dispersion[0]) - side[1] * dispersion[1]
#           impulse_pos = (self.lander.position[0] + ox, self.lander.position[1] + oy)
#           p = self._create_particle(
#               3.5,  # 3.5 is here to make particle speed adequate
#               impulse_pos[0],
#               impulse_pos[1],
#               m_power,
#           )  # particles are just a decoration
#           p.ApplyLinearImpulse(
#               (ox * MAIN_ENGINE_POWER * m_power, oy * MAIN_ENGINE_POWER * m_power),
#               impulse_pos,
#               True,
#           )
#           self.lander.ApplyLinearImpulse(
#               (-ox * MAIN_ENGINE_POWER * m_power, -oy * MAIN_ENGINE_POWER * m_power),
#               impulse_pos,
#               True,
#           )

#       s_power = 0.0
#       if (self.continuous and np.abs(action[1]) > 0.5) or (
#           not self.continuous and action in [1, 3]
#       ):
#           # Orientation engines
#           if self.continuous:
#               direction = np.sign(action[1])
#               s_power = np.clip(np.abs(action[1]), 0.5, 1.0)
#               assert s_power >= 0.5 and s_power <= 1.0
#           else:
#               direction = action - 2
#               s_power = 1.0
#           ox = tip[0] * dispersion[0] + side[0] * (
#               3 * dispersion[1] + direction * SIDE_ENGINE_AWAY / SCALE
#           )
#           oy = -tip[1] * dispersion[0] - side[1] * (
#               3 * dispersion[1] + direction * SIDE_ENGINE_AWAY / SCALE
#           )
#           impulse_pos = (
#               self.lander.position[0] + ox - tip[0] * 17 / SCALE,
#               self.lander.position[1] + oy + tip[1] * SIDE_ENGINE_HEIGHT / SCALE,
#           )
#           p = self._create_particle(0.7, impulse_pos[0], impulse_pos[1], s_power)
#           p.ApplyLinearImpulse(
#               (ox * SIDE_ENGINE_POWER * s_power, oy * SIDE_ENGINE_POWER * s_power),
#               impulse_pos,
#               True,
#           )
#           self.lander.ApplyLinearImpulse(
#               (-ox * SIDE_ENGINE_POWER * s_power, -oy * SIDE_ENGINE_POWER * s_power),
#               impulse_pos,
#               True,
#           )

#       self.world.Step(1.0 / FPS, 6 * 30, 2 * 30)

#       pos = self.lander.position
#       vel = self.lander.linearVelocity
#       state = [
#           (pos.x - VIEWPORT_W / SCALE / 2) / (VIEWPORT_W / SCALE / 2),
#           (pos.y - (self.helipad_y + LEG_DOWN / SCALE)) / (VIEWPORT_H / SCALE / 2),
#           vel.x * (VIEWPORT_W / SCALE / 2) / FPS,
#           vel.y * (VIEWPORT_H / SCALE / 2) / FPS,
#           self.lander.angle,
#           20.0 * self.lander.angularVelocity / FPS,
#           1.0 if self.legs[0].ground_contact else 0.0,
#           1.0 if self.legs[1].ground_contact else 0.0,
#       ]
#       assert len(state) == 8

#       reward = 0
#       shaping = (
#           -100 * np.sqrt(state[0] * state[0] + state[1] * state[1])
#           - 100 * np.sqrt(state[2] * state[2] + state[3] * state[3])
#           - 100 * abs(state[4])
#           + 10 * state[6]
#           + 10 * state[7]
#       )  # And ten points for legs contact, the idea is if you
#       # lose contact again after landing, you get negative reward
#       if self.prev_shaping is not None:
#           reward = shaping - self.prev_shaping
#       self.prev_shaping = shaping

#       reward -= (
#           m_power * 0.30
#       )  # less fuel spent is better, about -30 for heuristic landing
#       reward -= s_power * 0.03

#       terminated = False
#       if self.game_over or abs(state[0]) >= 1.0:
#           terminated = True
#           reward = -100
#       if not self.lander.awake:
#           terminated = True
#           reward = +100
#       self.renderer.render_step()
#       return np.array(state, dtype=np.float32), reward, terminated, False, {}


def is_lunar_lander(env: gym.Env) -> bool:
    env_id = getattr(getattr(env, "spec", None), "id", None)
    return env_id is not None and env_id.startswith("LunarLander")

def is_inverted_pendulum(env: gym.Env) -> bool:
    env_id = getattr(getattr(env, "spec", None), "id", None)
    return env_id is not None and env_id.startswith("InvertedPendulum")
  
  
def classify_lunar_lander_episode(env, info):
    """
    Classify a completed LunarLander-v2 episode.

    Gym 0.25.2, old step API.
    
    - env.unwrapped.game_over：着陆器主体是否发生碰撞；
    - env.unwrapped.lander.awake：着陆器是否仍处于活动状态；
    - info["TimeLimit.truncated"]：是否因为时间上限结束。
    
    game_over 判断的是着陆器主体碰撞，不是左右着陆腿接触地面。左右腿接触本身是正常着陆过程的一部分。
    other_failure 主要用于捕获飞出屏幕等非 crash 的自然终止情况。不能把它误认为成功。

    """
    base_env = env.unwrapped

    # TimeLimit wrapper termination
    if info.get("TimeLimit.truncated", False):
        return "time_limit"

    # game_over: collision or leaving the allowed horizontal area
    if base_env.game_over:
        return "crash"

    # The lander has come to rest
    if not base_env.lander.awake:
        return "success"

    # For example, the lander left the viewport
    return "other_failure"





def evaluate_lunar_lander(
    env,
    policy,
    num_episodes=100,
    max_ep_len=1000,
):
    episode_returns = []
    episode_lengths = []

    counts = {
        "success": 0,
        "crash": 0,
        "time_limit": 0,
        "other_failure": 0,
    }

    for _ in range(num_episodes):
        obs = env.reset()
        ep_return = 0.0
        ep_len = 0
        done = False
        info = {}

        while not done and ep_len < max_ep_len:
            # Adapt this line to your policy interface.
            action = policy.get_action(obs)

            obs, reward, done, info = env.step(action)

            ep_return += reward
            ep_len += 1

        episode_returns.append(ep_return)
        episode_lengths.append(ep_len)

        if done:
            outcome = classify_lunar_lander_episode(
                env, info
            )
        else:
            # Our own rollout limit was reached.
            outcome = "time_limit"

        counts[outcome] += 1

    metrics = {
        "LandingSuccessRate":
            counts["success"] / num_episodes,

        "CrashRate":
            counts["crash"] / num_episodes,

        "TimeLimitRate":
            counts["time_limit"] / num_episodes,

        "OtherFailureRate":
            counts["other_failure"] / num_episodes,

        "Eval_AverageReturn":
            np.mean(episode_returns),

        "Eval_StdReturn":
            np.std(episode_returns),

        "Eval_AverageEpLen":
            np.mean(episode_lengths),
    }

    return metrics


def add_lunar_lander_metrics(train_trajs, eval_trajs,logs):
    trajs = eval_trajs
    type ="Eval"

    LandingSuccessRate= np.mean([traj["episode_count"]["success"] for traj in trajs])
    CrashRate =  np.mean([traj["episode_count"]["crash"] for traj in trajs])
    TimeLimitRate = np.mean([traj["episode_count"]["time_limit"] for traj in trajs])
    OtherFailureRate = np.mean([traj["episode_count"]["other_failure"] for traj in trajs])
    logs[f"{type}_LandingSuccessRate" ] = LandingSuccessRate
    logs[f"{type}_CrashRate" ] = CrashRate
    logs[f"{type}_TimeLimitRate" ] = TimeLimitRate
    logs[f"{type}_OtherFailureRate" ] = OtherFailureRate
    return logs