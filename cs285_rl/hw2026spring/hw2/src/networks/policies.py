import itertools
from torch import nn
from torch.nn import functional as F
import torch.distributions as D
from torch import optim

import numpy as np
import torch
from torch.distributions import Categorical, Normal

from infrastructure import pytorch_util as ptu


class MLPPolicy(nn.Module):
    """Base MLP policy, which can take an observation and output a distribution over actions.

    This class should implement the `forward` and `get_action` methods. The `update` method should be written in the
    subclasses, since the policy update rule differs for different algorithms.
    """

    def __init__(
        self,
        ac_dim: int,
        ob_dim: int,
        discrete: bool,
        n_layers: int,
        layer_size: int,
        learning_rate: float,
    ):
        super().__init__()

        if discrete:
            self.logits_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            parameters = self.logits_net.parameters()
        else:
          # A stochastic policy learns two things:
          # - Where to act: the mean \(\mu_\theta(s)\).
          # - How much to explore: the standard deviation \(\sigma\).

            # the Gaussian policy used in continuous-action reinforcement learning.
            # Mean network: predicts the state-dependent mean of the Gaussian action policy
            self.mean_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            
            # State-independent, trainable log standard deviation
            # std = exp(logstd), ensuring std > 0
            # logstd is a learnable parameter vector representing the logarithm of the standard deviation of the Gaussian policy. 
            # Why use logstd instead of std?
            # Reason 1: Standard deviation must always be positive
            # Reason 2: Easier optimization
            # Why isn't logstd predicted by another neural network?
            # There are two common approaches.
            # Approach	Standard deviation	Characteristics
            # State-independent	One trainable vector logstd	Simpler, fewer parameters
            # State-dependent	Neural network predicts logstd(s)	Exploration can adapt to the state
            # Your CS285 implementation uses the first approach.
            # Notice that:
            # - The mean depends on the current state.
            # - The standard deviation does not depend on the current state.
            # - Both mean-network weights and logstd are trainable.
            # This is called a state-independent covariance Gaussian policy.
            
            self.logstd = nn.Parameter(
                torch.zeros(ac_dim, dtype=torch.float32, device=ptu.device)
            )
            # Combine all trainable policy parameters:
            # mean network parameters + log standard deviation
            parameters = itertools.chain([self.logstd], self.mean_net.parameters())

        self.optimizer = optim.Adam(
            parameters,
            learning_rate,
        )

        self.discrete = discrete

    @torch.no_grad()
    def get_action(self, obs: np.ndarray) -> np.ndarray:
        """Takes a single observation (as a numpy array) and returns a single action (as a numpy array).
  

        """
        # TODO: implement get_action
        if self.discrete:
          logits = self.forward(obs)
          dist = Categorical(logits=logits)
          action = dist.sample()
          return action
          
        else:
          # TODO:
          means,stds = self.forward(obs=obs)
          # Create Gaussian distribution
          dist = Normal(means, stds)
          action = dist.sample()
    
        return action

    def forward(self, obs: torch.FloatTensor):
        """
        This function defines the forward pass of the network.  You can return anything you want, but you should be
        able to differentiate through it. For example, you can return a torch.FloatTensor. You can also return more
        flexible objects, such as a `torch.distributions.Distribution` object. It's up to you!
        """
        if self.discrete:
            # TODO: define the forward pass for a policy with a discrete action space.
            logits = self.logits_net(obs)
            return logits
        else:
            # TODO: define the forward pass for a policy with a continuous action space.
            # predict the action means by obs
            means = self.mean_net(obs)
            # get the state-independent logstd from the trainable parameters
            stds =  torch.exp(self.logstd)
            return means, stds

    def update(self, obs: np.ndarray, actions: np.ndarray, *args, **kwargs) -> dict:
        """
        Performs one iteration of gradient descent on the provided batch of data. You don't need to implement this
        method in the base class, but you do need to implement it in the subclass.
        """
        raise NotImplementedError


class MLPPolicyPG(MLPPolicy):
    """Policy subclass for the policy gradient algorithm."""

    def update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        advantages: np.ndarray,
    ) -> dict:
        """Implements the policy gradient actor update."""
        # obs = (transactions, obs_dim) 
        # actions = (transactions, act_dim)
        # advantages = (transactions,)
        obs = ptu.from_numpy(obs)
        actions = ptu.from_numpy(actions)
        advantages = ptu.from_numpy(advantages)
        
    
        # TODO: compute the policy gradient actor loss
        if self.discrete:
          # .long() converts floating-point values to integers by truncating the fractional parts:
          actions = actions.long()
          
          # obs.shape         # [32, 4]
          # actions.shape     # [32, 2]
          # advantages.shape  # [32]
          # logist.shape      # [32,2]
          logits = self.forward(obs=obs)
          
          # fixed: returned a single batch-mean scalar with your PyTorch 2.9.1, 
          # negative_log_prob =  torch.nn.functional.cross_entropy(logits, target=actions,reduce=None)
          negative_log_probs = F.cross_entropy(logits, target=actions, reduction="none")
          # We want to maximize the expected return, But PyTorch optimizers perform gradient descent, minimizing a loss.
          loss = (negative_log_probs * advantages.detach()).mean()
          
          # method-2:
          # dist = Categorical(logits=logits)
          # log_probs.shape   # [32]
          # log_probs = dist.log_prob(actions)
          # loss = -(log_probs*advantages.detach()).mean()
        else:
          actions = actions.float()
          # for continus loss -> mean squared error
          # Error: MSE trains the network to reproduce the sampled actions, whereas Policy Gradient should maximize the probability of actions that produced higher advantages.
          # predict_actions = self.forward(obs=obs)
          # loss = F.mse_loss(predict_actions,target=actions)
          
          # In supervised learning, MSE is appropriate when you have input-target pairs,and want a model to predict the target action.
          # But in Policy Gradient, the collected actions are not ground-truth labels. They are samples from the current stochastic policy
          # We want to:
          # - Increase the probability of actions with positive advantages.
          # - Decrease the probability of actions with negative advantages.
          
          # obs.shape         # [32, 17]
          # actions.shape     # [32, 6]
          # advantages.shape  # [32]
          # means.shape       # [32,6]
          # stds.shape        # [6]
          means, stds = self.forward(obs=obs)
          dist = Normal(means,stds)
          # The Gaussian distribution calculates the log probability independently for each action dimension.
          # log_prob.shape    #[32,6]
          log_probs = dist.log_prob(actions)
          # ERROR: our policy gradient requires the probability of the entire action vector, not six independent loss values.
          # loss = -(log_probs* advantages.detach()).mean()
          log_probs = log_probs.sum(dim=-1)
          # MSE is appropriate for your critic/value network, which predicts returns.
          # Log-probability weighted by advantages is appropriate for your stochastic actor/policy network.
          # The actor learns which actions are better; the critic learns how good a state is.
          loss = -(log_probs* advantages.detach()).mean()
          
          # with torch.no_grad():
          #   print(f"stds:{stds.cpu().numpy()}")
          
        # TODO: perform an optimizer step
        self.optimizer.zero_grad()
        loss.backward()
        
        # grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=0.5)
        # print("Gradient norm:", grad_norm.item())
        
        self.optimizer.step()  
        return {
            "Actor Loss": loss.item(),
        }
