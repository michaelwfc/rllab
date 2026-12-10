import itertools
from torch import nn
from torch.nn import functional as F
from torch import optim

import numpy as np
import torch
from torch import distributions

from infrastructure import pytorch_util as ptu


class ValueCritic(nn.Module):
    """Value network, which takes an observation and outputs a value for that observation."""

    def __init__(
        self,
        ob_dim: int, 
        n_layers: int,
        layer_size: int,
        learning_rate: float,
    ):
        super().__init__()

        self.network = ptu.build_mlp(
            input_size=ob_dim,
            output_size=1,
            n_layers=n_layers,
            size=layer_size,
        ).to(ptu.device)

        self.optimizer = optim.Adam(
            self.network.parameters(),
            learning_rate,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # TODO: implement the forward pass of the critic network
        values = self.network(obs)
        # Squeeze the last dimension from (batch_size, 1) a 2D tensor to get a shape of (batch_size,) 1D tensor, to match the return/advanctage
        values=  values.squeeze(-1)  
        return values
        

    def update(self, obs: np.ndarray, q_values: np.ndarray) -> dict:
        """You collected a batch of trajectories, so you have training data:
        \[\mathcal D=\{(s_t,a_t,G_t)\}_{t=1}^{N}\]

        For critic training, we primarily need the pairs:
        \[\{(s_t,G_t)\}_{t=1}^{N}\]

        The action \(a_t\) is not directly needed to train a state-value baseline.
        """
        obs = ptu.from_numpy(obs)
        q_values = ptu.from_numpy(q_values)

        # TODO: compute the loss using the observations and q_values
        values= self.forward(obs)
        values = values.squeeze(-1)
        # mean square error between the predict_values and q_values
        # loss = (values - q_values)**2.mean()
        loss = F.mse_loss(values,q_values)

        # TODO: perform an optimizer step
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return {
            "Baseline Loss": loss.item(),
        }