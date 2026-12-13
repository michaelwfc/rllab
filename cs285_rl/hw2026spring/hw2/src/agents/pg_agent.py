from typing import Optional, Sequence
import numpy as np
import torch

from networks.critics import ValueCritic
from networks.policies import MLPPolicyPG
from infrastructure import pytorch_util as ptu
from torch import nn


class PGAgent(nn.Module):
    def __init__(
        self,
        ob_dim: int,
        ac_dim: int,
        discrete: bool,
        n_layers: int,
        layer_size: int,
        gamma: float,
        learning_rate: float,
        use_baseline: bool,
        use_reward_to_go: bool,
        baseline_learning_rate: Optional[float],
        baseline_gradient_steps: Optional[int],
        gae_lambda: Optional[float],
        normalize_advantages: bool,
    ):
        super().__init__()

        # create the actor (policy) network
        self.actor = MLPPolicyPG(
            ac_dim, ob_dim, discrete, n_layers, layer_size, learning_rate
        )

        # create the critic (baseline) network, if needed
        if use_baseline:
            self.critic = ValueCritic(
                ob_dim, n_layers, layer_size, baseline_learning_rate
            )
            self.baseline_gradient_steps = baseline_gradient_steps
        else:
            self.critic = None

        # other agent parameters
        self.gamma = gamma
        self.use_reward_to_go = use_reward_to_go
        self.gae_lambda = gae_lambda
        self.normalize_advantages = normalize_advantages

    def update(
        self,
        obs: Sequence[np.ndarray],
        actions: Sequence[np.ndarray],
        rewards: Sequence[np.ndarray],
        terminals: Sequence[np.ndarray],
    ) -> dict:
        """The train step for PG involves updating its actor using the given observations/actions and the calculated
        qvals/advantages that come from the seen rewards.

        Each input is a list of NumPy arrays, where each array corresponds to a single trajectory. The batch size is the
        total number of samples across all trajectories (i.e. the sum of the lengths of all the arrays).
        """

        # step 1: calculate Q values of each (s_t, a_t) point, using rewards (r_0, ..., r_t, ..., r_T)
        # Calculate Q-values per episode: Preserve episode boundaries
        q_values: Sequence[np.ndarray] = self._calculate_q_vals(rewards)

        # TODO: flatten the lists of arrays into single arrays, so that the rest of the code can be written in a vectorized way. obs, actions, rewards, terminals, and q_values should all be arrays with a leading dimension of `batch_size` beyond this point.
        
        
        # The goal is to make subsequent calculations, such as advantage estimation and policy-gradient training, operate on the entire batch using NumPy/PyTorch vectorized operations instead of processing one episode at a time.
        # data transformation： converting a batch of variable-length trajectories into flat arrays of individual transitions.
        # 1. Before flattening: data is organized by episode
        # Data	Episode 1	Episode 2	Episode 3
        # obs	(3, obs_dim)	(2, obs_dim)	(4, obs_dim)
        # actions	(3,)	(2,)	(4,)
        # rewards	(3,)	(2,)	(4,)
        # 2. After flattening: data is organized by transition
        # Instead of organizing data by episode, concatenate all transitions together.
        # obs.shape = (9, obs_dim)
        # actions.shape = (9,)
        # rewards.shape = (9,)
        obs = np.concatenate(obs,axis=0)
        actions = np.concatenate(actions,axis=0)
        rewards = np.concatenate(rewards,axis=0)
        q_values = np.concatenate(q_values,axis=0)
        terminals = np.concatenate(terminals, axis=0)
        # 3. What does batch_size mean here?
        # \(N\): number of collected episodes.
        # \(T_i\): length of episode \(i\).
        # batch_size: total number of transitions collected.
        # It does NOT mean the number of episodes. This distinction is important because policy-gradient training operates on individual state-action transitions.
        # 4. Why flatten? To enable vectorized computation
        # No episode-level Python loop is needed for the neural-network forward pass or policy-gradient loss.
        # 5. A critical detail: calculate Q-values BEFORE flattening
        # Because reward-to-go must be calculated independently within each episode.
        
        

        # step 2: calculate advantages from Q values
        advantages: np.ndarray = self._estimate_advantage(
            obs, rewards, q_values, terminals
        )

        # step 3: use all datapoints (s_t, a_t, adv_t) to update the PG actor/policy
        # TODO: update the PG actor/policy network once using the advantages
        info: dict = self.actor.update(obs, actions, advantages)

        # step 4: if needed, use all datapoints (s_t, a_t, q_t) to update the PG critic/baseline
        if self.critic is not None:
            # TODO: perform `self.baseline_gradient_steps` updates to the critic/baseline network
            # It means: use the collected training data to train the critic (value network) multiple times, where the number of training iterations is controlled by self.baseline_gradient_steps.
            critic_losses = []
            for i in range(self.baseline_gradient_steps):
              critic_loss = self.critic.update(obs=obs, q_values=q_values)
              critic_losses.append(critic_loss)
              
            critic_info = {"Critic Mean Loss":np.mean(critic_losses)}

            info.update(critic_info)

        return info

    def _discounted_return(self, rewards: Sequence[float]) -> Sequence[float]:
        """
        Helper function which takes a list of rewards {r_0, r_1, ..., r_t', ... r_T} and returns
        a list where each index t contains sum_{t'=0}^T gamma^t' r_{t'}

        Note that all entries of the output list should be the exact same because each sum is from 0 to T (and doesn't
        involve t)!
    
        """

        T= len(rewards)
        indices = np.arange(T)
        discount_factors = self.gamma**indices
        q_sum = np.multiply(rewards, discount_factors).sum()
        q = np.array([q_sum]*T)
          
        return q

    def _discounted_reward_to_go(self, rewards: Sequence[float]) -> Sequence[float]:
        """
        Helper function which takes a list of rewards {r_0, r_1, ..., r_t', ... r_T} and returns a list where the entry
        in each index t is sum_{t'=t}^T gamma^(t'-t) * r_{t'}.
        For CS285, I would actually recommend understanding the reverse recurrence:
        \[\boxed{G_t=r_t+\gamma G_{t+1}}\]
        with:\[G_{T-1}=r_{T-1}\]
        This is \(O(T)\), whereas explicitly constructing and multiplying the triangular matrix costs \(O(T^2)\).
        """
        T= len(rewards)
        # Handle an empty episode
        if T == 0:
            return np.array([], dtype=np.float32)

        # Preallocate output array
        q = np.zeros(T, dtype=np.float32)
        q[T-1]= rewards[T-1]
        
        for t in range(T-2,-1,-1):
          q[t] = rewards[t] + self.gamma*q[t+1]
   
        return q

    def _calculate_q_vals(self, rewards: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        """Monte Carlo estimation of the Q function."""

        if not self.use_reward_to_go:
            # Case 1: in trajectory-based PG, we ignore the timestep and instead use the discounted return for the entire
            # trajectory at each point.
            # In other words: Q(s_t, a_t) = sum_{t'=0}^T gamma^t' r_{t'}
            # TODO: use the helper function self._discounted_return to calculate the Q-values
            """
              The input rewards:  is a list of rewards from each episode with differenct length
              Target: calculate discounted rewards for each episode independently, using a discount-factor sequence whose length matches that episode's length.
              
              The key idea is that episodes have different lengths, so you should generate the discount sequence dynamically for each episode rather than creating one fixed-length sequence for the entire batch.
              
              percedo code: 
              qs= []
              for episode_rewards in rewards:
                T= len(episode_rewards)
                indices = =np.arange(T)
                discount_factors = gamma**indices
                q = np.multiply(episode_rewards, discount_factors)
                qs.append(q)

              You would repeat this operation for every episode in the outer list.
            
            """
            q_values = [self._discounted_return(rewards=episode_rewards) for episode_rewards in rewards]
        else:
            # Case 2: in reward-to-go PG, we only use the rewards after timestep t to estimate the Q-value for (s_t, a_t).
            # In other words: Q(s_t, a_t) = sum_{t'=t}^T gamma^(t'-t) * r_{t'}
            # TODO: use the helper function self._discounted_reward_to_go to calculate the Q-values
            q_values = [self._discounted_reward_to_go(rewards=episode_rewards) for episode_rewards in rewards]

        return q_values

    def _estimate_advantage(
        self,
        obs: np.ndarray,
        rewards: np.ndarray,
        q_values: np.ndarray,
        terminals: np.ndarray,
    ) -> np.ndarray:
        """Computes advantages by (possibly) subtracting a value baseline from the estimated Q-values.

        Operates on flat 1D NumPy arrays.
        """
        if self.critic is None:
            # TODO: if no baseline, then what are the advantages?
            advantages = q_values
        else:
            # TODO: run the critic and use it as a baseline
            obs = ptu.from_numpy(obs)
            values = self.critic.forward(obs)
            values =ptu.to_numpy(values)
            assert values.shape == q_values.shape

            if self.gae_lambda is None:
                # TODO: if using a baseline, but not GAE, what are the advantages?
                advantages = q_values - values
            else:
                # TODO: implement GAE
                batch_size = obs.shape[0]

                # HINT: append a dummy T+1 value for simpler recursive calculation
                # gae_t = delta_t + lambda * gat_t+1
                values = np.append(values, [0])
                advantages = np.zeros(batch_size + 1)

                for i in reversed(range(batch_size)):
                    # TODO: recursively compute advantage estimates starting from timestep T.
                    # HINT: use terminals to handle edge cases. terminals[i] is 1 if the state is the last in its trajectory, and 0 otherwise.
                    if terminals[i] ==1:
                      last_value = 0
                      last_advantage = 0
                      
                    else:
                      last_value =  values[i+1]
                      last_advantage = advantages[i+1]
                      
                    delta_t = rewards[i] +  self.gamma * last_value - values[i]
                    advantages[i] = delta_t + self.gamma * self.gae_lambda * last_advantage

                # remove dummy advantage
                advantages = advantages[:-1]

        # TODO: normalize the advantages to have a mean of zero and a standard deviation of one within the batch
        if self.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages
