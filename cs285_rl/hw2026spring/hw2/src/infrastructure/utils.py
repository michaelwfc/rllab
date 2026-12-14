from collections import OrderedDict
import numpy as np
import copy
from networks.policies import MLPPolicy
import gym
import cv2
from infrastructure import pytorch_util as ptu
from typing import Dict, Tuple, List
import torch
from infrastructure.gym_utils import is_lunar_lander,classify_lunar_lander_episode
############################################
############################################


def sample_trajectory(
    env: gym.Env, policy: MLPPolicy, max_length: int, render: bool = False
) -> Dict[str, np.ndarray]:
    """Sample a rollout in the environment from a policy.
    
    REINFORCE: Sample from the policy (stochastic action)

    Why does REINFORCE sample actions instead of always using the max probalbity/mean?
    If we always select the most probable action \(a_1\), we never discover that \(a_2\) produces a much higher reward.
    Sampling allows the agent to explore different actions.
    More importantly, REINFORCE learns by adjusting the probability of sampled actions according to their advantages:
    - Positive advantage: increase the probability of the sampled action.
    - Negative advantage: decrease the probability of the sampled action.
    This is the core mechanism behind stochastic policy-gradient learning.
    
    
    The distinction is that training needs exploration and a valid policy-gradient estimator, while evaluation usually wants stable performance.
    
    """
    # Environment provides observation, ob = [state_dim]
    ob = env.reset()
    obs, acs, rewards, next_obs, terminals, image_obs = [], [], [], [], [], []
    steps = 0
    
    is_lunar_env = is_lunar_lander(env)
    # counts for luna landing
    episode_count = {
        "success": 0,
        "crash": 0,
        "time_limit": 0,
        "other_failure": 0,
    }
        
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
        # The intention is to ensure that observations are converted to the expected dtype.
        # By default, PyTorch neural network parameters (nn.Linear, etc.) use torch.float32 (single precision), not torch.float64 (double precision).
        ac = policy.get_action(torch.tensor(ob,dtype=torch.float32)) # (action_dim,)

        # TODO: take that action and get reward and next ob
        # Older Gym versions commonly use:
        # Variable	Meaning
        # next_ob	State after taking the action
        # rew	Reward received for that transition
        # done	Whether the episode has ended
        # info	Additional environment information, TimeLimit.truncated=False indicates this was not the Gym time-limit cutoff.

        
        # action clipping in HalfCheetah.
        # There are two approaches:
        # 1. Simple clipping (common in introductory RL implementations): Sample from a Gaussian, clip the action, but calculate log probability using the original Gaussian. This is an approximation.
        # 2. Correct bounded policy (mathematically principled): Transform a Gaussian sample through tanh, then calculate the log probability of the transformed action using the change-of-variables formula.
        env_action = prepare_env_action(env,action=ac)
        
        # One call to env.step(env_action) means one environment time step, not one fixed amount of real-world computer time.
        # The duration represented by one step depends on the environment's simulation configuration.
        # The environment advances its simulated world, calculates the reward, and returns the next observation.
        #   The important distinction is between:
        # - Simulation time: How much time passes in the simulated physical world.
        # - Wall-clock time: How long your computer takes to execute env.step().
        # CartPole: one step = 0.02 seconds
        # In the standard Gym CartPole environment, the physical simulation uses：\delta t=0.02
        
        # HalfCheetah: one step = 0.05 seconds
        # HalfCheetah-v4 uses MuJoCo for physical simulation.
        # frame_skip = 5
        # model.opt.timestep = 0.01
        
        next_ob, rew, done, info = env.step(action=env_action)
        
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
            # for lunarlanding , we want to know the sucess landing rate
            if is_lunar_env:
              if done:
                outcome = classify_lunar_lander_episode(env, info)
              else:
                # Our own rollout limit was reached.
                outcome = "time_limit"
                
              episode_count[outcome] += 1
               
            break


    return {
        "observation": np.array(obs, dtype=np.float32),
        "image_obs": np.array(image_obs, dtype=np.uint8),
        "reward": np.array(rewards, dtype=np.float32),
        "action": np.array(acs, dtype=np.float32),
        "next_observation": np.array(next_obs, dtype=np.float32),
        "terminal": np.array(terminals, dtype=np.float32),
        "episode_count":episode_count
    }



def prepare_env_action(env: gym.Env, action: torch.Tensor):
    if isinstance(env.action_space, gym.spaces.Box):
        # Continuous action space
        action = torch.clamp(
            action,
            min=torch.as_tensor(env.action_space.low, device=action.device),
            max=torch.as_tensor(env.action_space.high, device=action.device)
        )
        # return action.squeeze(0).detach().cpu().numpy()

    elif isinstance(env.action_space, gym.spaces.Discrete):
        # Discrete action space
        # return int(action.item())
        pass

    else:
        raise NotImplementedError(f"Unsupported action space: {env.action_space}")
            
    # This works because:
    # - CartPole: a scalar tensor becomes a NumPy scalar.
    # - HalfCheetah: a six-element tensor becomes a NumPy array of shape (6,).
    # action=ac.item(): .item() extracts a Python scalar from a tensor containing exactly one element.
    if isinstance(action,torch.Tensor):
      # remove the batch dimension before calling env.step(): (1, 6) -> (6, )
      if action.dim()>1:
        action = action.squeeze(0).detach().cpu().numpy()
      else:
        action = action.detach().cpu().numpy()
    return action
            

def sample_trajectories(
    env: gym.Env,
    policy: MLPPolicy,
    min_timesteps_per_batch: int,
    max_length: int,
    render: bool = False,
) -> Tuple[List[Dict[str, np.ndarray]], int]:
    """Collect rollouts using policy until we have collected min_timesteps_per_batch steps.
    Training: sample trajectories to estimate gradients and update the policy.
    Evaluation: sample trajectories to estimate performance, without updating the policy.

    """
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
