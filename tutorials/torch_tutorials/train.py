from typing import Sequence
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical



def train_classification_cross_entropy_loss():
  # Example dataset
  inputs = torch.randn(5, 4)       # 5 samples, 4 input features
  labels = torch.tensor([0, 1, 1, 0, 1])  # class indices

  # A simple classifier
  classifier_model = nn.Sequential(
      nn.Linear(4, 64),
      nn.Tanh(),
      nn.Linear(64, 2)
  )

  optimizer = optim.Adam(classifier_model.parameters(), lr=1e-3)

  # Forward pass: calculate logits
  logits = classifier_model(inputs)  # [5, 2]
  
  # Convert logits to probabilities
  # probilities = nn.functional.softmax(logits,dim=-1)
  
  # Cross-entropy loss
  # cross_entropy() accept logits instead of probabilities
  loss = nn.functional.cross_entropy(logits, labels)
  
  dist = Categorical(logits=logits)
  # loss2= - dist.log_prob(labels).mean()
  # assert (loss.item() - loss2.item()) < 0.0001

 
  # Backpropagation
  optimizer.zero_grad()
  loss.backward()
  optimizer.step()
  
  

def train_policy():
  # Example dataset
  states = torch.randn(5, 4)       # 5 samples, 4 input features
  advantages = torch.rand(5, 4)

  # A simple policy
  policy_model = nn.Sequential(
      nn.Linear(4, 64),
      nn.Tanh(),
      nn.Linear(64, 2)
  )

  optimizer = optim.Adam(policy_model.parameters(), lr=1e-3)

  # Forward pass: calculate logits
  logits = policy_model(states)  # [5, 2]
  

  dist = Categorical(logits=logits)  
  actions = dist.sample()
  
  log_prob = dist.log_prob(actions)
  
  loss = -(log_prob* advantages.detach()).mean()
  


 
  # Backpropagation
  optimizer.zero_grad()
  loss.backward()
  optimizer.step()


def _discounted_return() -> Sequence[float]:
    """
    Helper function which takes a list of rewards {r_0, r_1, ..., r_t', ... r_T} and returns
    a list where each index t contains sum_{t'=0}^T gamma^t' r_{t'}

    Note that all entries of the output list should be the exact same because each sum is from 0 to T (and doesn't
    involve t)!

    """
    rewards = [1, 1, 1, 1]
    gamma = 0.9

    T= len(rewards)
    indices = np.arange(T)
    discount_factors = gamma**indices
    q_sum = np.multiply(rewards, discount_factors).sum()
    q = np.array([q_sum]*T)
    # [3.439, 3.439, 3.439, 3.439]  
    return q
      
def _discounted_reward_to_go() -> Sequence[float]:
    """
    Helper function which takes a list of rewards {r_0, r_1, ..., r_t', ... r_T} and returns a list where the entry
    in each index t is sum_{t'=t}^T gamma^(t'-t) * r_{t'}.
    
    For CS285, I would actually recommend understanding the reverse recurrence:
    \[\boxed{G_t=r_t+\gamma G_{t+1}}\],
    \[G_{T-1}=r_{T-1}\]

    """
    rewards = [1, 1, 1, 1]
    gamma = 0.9
    
    T= len(rewards)
    # Handle an empty episode
    if T == 0:
        return np.array([], dtype=np.float32)

    # Preallocate output array
    q = np.zeros(T, dtype=np.float32)
    q[T-1]= rewards[T-1]
    
    for t in range(T-2,-1,-1):
      q[t] = rewards[t] + gamma*q[t+1]
    # [3.439, 2.71, 1.9, 1]
    return q
      
          
  
if __name__ =="__main__":
  # train_classification_cross_entropy_loss()
  # train_policy()
  _discounted_return()
  # _discounted_reward_to_go()