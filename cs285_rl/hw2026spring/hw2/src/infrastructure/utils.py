from collections import OrderedDict
import numpy as np
import copy
from networks.policies import MLPPolicy
import gym
import cv2
from infrastructure import pytorch_util as ptu
from typing import Dict, Tuple, List
import torch

############################################
############################################


def sample_trajectory(
    env: gym.Env, policy: MLPPolicy, max_length: int, render: bool = False
) -> Dict[str, np.ndarray]:
    """Sample a rollout in the environment from a policy."""
    # Environment provides observation, ob = [state_dim]
    ob = env.reset()
    obs, acs, rewards, next_obs, terminals, image_obs = [], [], [], [], [], []
    steps = 0
    while True:
        # render an image
        if render:
            if hasattr(env, "sim"):
                img = env.sim.render(camera_name="track", height=500, width=500)[::-1]
            else:
                img = env.render(mode="single_rgb_array")
            image_obs.append(
                cv2.resize(img, dsize=(250, 250), interpolation=cv2.INTER_CUBIC)
            )

        # TODO use the most recent ob to decide what to do
        # Sample an action from the policy distribution
        ac = policy.get_action(torch.tensor(ob)) # (action_dim,)

        # TODO: take that action and get reward and next ob
        # Older Gym versions commonly use:
        # Variable	Meaning
        # next_ob	State after taking the action
        # rew	Reward received for that transition
        # done	Whether the episode has ended
        # info	Additional environment information, TimeLimit.truncated=False indicates this was not the Gym time-limit cutoff.

        next_ob, rew, done, info = env.step(action=ac.item())
        
        # TODO rollout can end due to done, or due to max_length
        steps += 1
        rollout_done = True if steps>=max_length or done==True else False
        
        # In CartPole, getting done=True does not mean the reward for that step must be zero.
        # In fact, receiving reward=1.0 on the terminal step is the expected behavior.
        # The terminal transition is still a valid transition:
        # The environment gives the reward associated with that transition, then reports that the episode has terminated.

        # Your code currently records both as rollout_done=True. This is a simplified implementation used by some older RL assignments, but it can lose information about whether bootstrapping should occur.
        # Modern Gymnasium makes this distinction explicit:
        # In modern Gymnasium, the usual interface is:
        # next_obs, reward, terminated, truncated, info = env.step(action)
        # terminated=True: the MDP episode genuinely ended.
        # truncated=True: the episode was stopped by an external time limit.
        # done = terminated or truncated
        # For value-function bootstrapping, this distinction matters.

        # record result of taking that action
        obs.append(ob)
        acs.append(ac)
        rewards.append(rew)
        next_obs.append(next_ob)
        terminals.append(rollout_done)

        ob = next_ob  # jump to next timestep
                # end the rollout if the rollout ended
        if rollout_done:
            break


    return {
        "observation": np.array(obs, dtype=np.float32),
        "image_obs": np.array(image_obs, dtype=np.uint8),
        "reward": np.array(rewards, dtype=np.float32),
        "action": np.array(acs, dtype=np.float32),
        "next_observation": np.array(next_obs, dtype=np.float32),
        "terminal": np.array(terminals, dtype=np.float32),
    }


def sample_trajectories(
    env: gym.Env,
    policy: MLPPolicy,
    min_timesteps_per_batch: int,
    max_length: int,
    render: bool = False,
) -> Tuple[List[Dict[str, np.ndarray]], int]:
    """Collect rollouts using policy until we have collected min_timesteps_per_batch steps."""
    timesteps_this_batch = 0
    trajs = []
    while timesteps_this_batch < min_timesteps_per_batch:
        # collect rollout
        traj = sample_trajectory(env, policy, max_length, render)
        trajs.append(traj)

        # count steps
        timesteps_this_batch += get_traj_length(traj)
    return trajs, timesteps_this_batch


def sample_n_trajectories(
    env: gym.Env, policy: MLPPolicy, ntraj: int, max_length: int, render: bool = False
):
    """Collect ntraj rollouts."""
    trajs = []
    for _ in range(ntraj):
        # collect rollout
        traj = sample_trajectory(env, policy, max_length, render)
        trajs.append(traj)
    return trajs


def compute_metrics(trajs, eval_trajs):
    """Compute metrics for logging.
    Metric	Meaning	Your Iteration 99
    Eval_AverageReturn	Average total reward across evaluation episodes	9.37
    Eval_StdReturn	Standard deviation of evaluation returns	0.65
    Eval_MaxReturn	Best evaluation episode return	10
    Eval_MinReturn	Worst evaluation episode return	8
    Eval_AverageEpLen	Average evaluation episode length	9.37
    Train_AverageReturn	Average return from training episodes	9.38
    Train_StdReturn	Standard deviation of training returns	0.72
    Train_MaxReturn	Best training episode return	11
    Train_MinReturn	Worst training episode return	8
    Actor Loss	Policy-gradient loss for this iteration	-0.076
    Train_EnvstepsSoFar	Cumulative environment transitions collected	100,462
    TimeSinceStart	Elapsed training time in seconds	26.99
    
    """

    # returns, for logging
    train_returns = [traj["reward"].sum() for traj in trajs]
    eval_returns = [eval_traj["reward"].sum() for eval_traj in eval_trajs]

    # episode lengths, for logging
    train_ep_lens = [len(traj["reward"]) for traj in trajs]
    eval_ep_lens = [len(eval_traj["reward"]) for eval_traj in eval_trajs]

    # decide what to log
    logs = OrderedDict()
    logs["Eval_AverageReturn"] = np.mean(eval_returns)
    logs["Eval_StdReturn"] = np.std(eval_returns)
    logs["Eval_MaxReturn"] = np.max(eval_returns)
    logs["Eval_MinReturn"] = np.min(eval_returns)
    logs["Eval_AverageEpLen"] = np.mean(eval_ep_lens)

    logs["Train_AverageReturn"] = np.mean(train_returns)
    logs["Train_StdReturn"] = np.std(train_returns)
    logs["Train_MaxReturn"] = np.max(train_returns)
    logs["Train_MinReturn"] = np.min(train_returns)
    logs["Train_AverageEpLen"] = np.mean(train_ep_lens)

    return logs


def convert_listofrollouts(trajs):
    """
    Take a list of rollout dictionaries and return separate arrays, where each array is a concatenation of that array
    from across the rollouts.
    """
    observations = np.concatenate([traj["observation"] for traj in trajs])
    actions = np.concatenate([traj["action"] for traj in trajs])
    next_observations = np.concatenate([traj["next_observation"] for traj in trajs])
    terminals = np.concatenate([traj["terminal"] for traj in trajs])
    concatenated_rewards = np.concatenate([traj["reward"] for traj in trajs])
    unconcatenated_rewards = [traj["reward"] for traj in trajs]
    return (
        observations,
        actions,
        next_observations,
        terminals,
        concatenated_rewards,
        unconcatenated_rewards,
    )


def get_traj_length(traj):
    return len(traj["reward"])
