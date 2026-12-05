import itertools
from torch import nn
from torch.nn import functional as F
import torch.distributions as D
from torch import optim

import numpy as np
import torch
from torch.distributions import Categorical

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
            self.mean_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            self.logstd = nn.Parameter(
                torch.zeros(ac_dim, dtype=torch.float32, device=ptu.device)
            )
            parameters = itertools.chain([self.logstd], self.mean_net.parameters())

        self.optimizer = optim.Adam(
            parameters,
            learning_rate,
        )

        self.discrete = discrete

    @torch.no_grad()
    def get_action(self, obs: np.ndarray) -> np.ndarray:
        """Takes a single observation (as a numpy array) and returns a single action (as a numpy array)."""
        # TODO: implement get_action
        if self.discrete:
          logits = self.forward(obs)
          dist = Categorical(logits=logits)
          action = dist.sample()
          return action
          
        else:
          # TODO:
          pass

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
            mean = self.mean_net(obs)
            logstd = self.logstd(obs)
            return mean, logstd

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
        actions = ptu.from_numpy(actions).long()
        advantages = ptu.from_numpy(advantages)
        
    
        # TODO: compute the policy gradient actor loss
        logits = self.forward(obs=obs)
        # fixed: returned a single batch-mean scalar with your PyTorch 2.9.1, 
        # negative_log_prob =  torch.nn.functional.cross_entropy(logits, target=actions,reduce=None)
        
        negative_log_prob = F.cross_entropy(logits, target=actions, reduction="none")
        # We want to maximize the expected return, But PyTorch optimizers perform gradient descent, minimizing a loss.
        loss = (negative_log_prob * advantages.detach()).mean()
        
        # TODO: perform an optimizer step
        self.optimizer.zero_grad()
        loss.backward()
        
        # grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=0.5)
        # print("Gradient norm:", grad_norm.item())
        
        self.optimizer.step()  
        return {
            "Actor Loss": loss.item(),
        }
