# Policy Gradients — Lecture Summary

UC Berkeley CS 285 · Sergey Levine · Lecture 5 · Based on the 23-slide PDF

## 1. Concept Overview

Policy Gradient is a family of model-free, policy-based reinforcement learning algorithms that directly optimize the policy parameters using gradient ascent.

Instead of learning a value function first and then deriving a policy (as in value-based methods), Policy Gradient directly learns:

\[ \pi_\theta(a_t|s_t) \]

where:

- \(s_t\): State at time \(t\).
- \(a_t\): Action taken at time \(t\).
- \(\pi_\theta\): Parameterized policy, usually a neural network.
- \(\theta\): Policy network parameters.

The fundamental idea:

> Increase the probability of actions that lead to higher returns, and decrease the probability of actions that lead to lower returns.

The lecture develops this idea through four parts:

| Part | Topic                             | Main objective                                                                   |
| ---- | --------------------------------- | -------------------------------------------------------------------------------- |
| 1    | REINFORCE: Basic Policy Gradients | Derive the policy gradient mathematically                                        |
| 2    | Understanding Policy Gradients    | Understand its relationship with maximum likelihood and trial-and-error learning |
| 3    | Variance Reduction                | Address high variance using baselines and causality                              |
| 4    | Practical Implementation          | Implement policy gradients using automatic differentiation                       |

## 2. Part 1 — REINFORCE: Basic Policy Gradients

### 2.1 The RL optimization objective

Why do we need Policy Gradients?

Our objective is to find the optimal policy parameters that maximize the expected cumulative reward.

\[ \boxed{ \theta^* = \arg\max_\theta J(\theta) } \]

where:

\[ J(\theta) = \mathbb{E}_{\tau\sim p_\theta(\tau)} \left[ \sum_{t=1}^{H}r(s_t,a_t) \right] \]

Here:

- \(\tau\): A trajectory (a sequence of states and actions).
- \(H\): Episode horizon.
- \(r(s_t,a_t)\): Immediate reward.
- \(p_\theta(\tau)\): Probability distribution over trajectories induced by policy \(\pi_\theta\).

The trajectory probability is:

\[ p_\theta(\tau) = p(s_1) \prod_{t=1}^{H} \pi_\theta(a_t|s_t) p(s_{t+1}|s_t,a_t) \]

Notice that the trajectory probability depends on the policy parameters \(\theta\).

The challenge: How can we calculate the gradient of the expected reward with respect to policy parameters?

\[ \nabla_\theta J(\theta) \]

### 2.2 The likelihood ratio trick (Log-derivative trick)

This is the central mathematical technique behind Policy Gradients.

Start with:

\[ J(\theta) = \mathbb{E}_{\tau\sim p_\theta(\tau)} \left[ \underbrace{ \sum_{t=1}^{H}r(s_t,a_t) }_{r(\tau)}\right ] = \int p_\theta(\tau)r(\tau)d\tau \]

Differentiate both sides:

\[ \nabla_\theta J(\theta) = \int \nabla_\theta p_\theta(\tau)r(\tau)d\tau \]

Now introduce the identity:

\[ \boxed{ \nabla_\theta p_\theta(\tau) = p_\theta(\tau) \nabla_\theta\log p_\theta(\tau) } \]

This follows directly from the chain rule:

\[ \nabla_\theta\log p_\theta(\tau) = \frac{\nabla_\theta p_\theta(\tau)} {p_\theta(\tau)} \]

Substituting:

\[ \nabla_\theta J(\theta) = \int p_\theta(\tau) \nabla_\theta\log p_\theta(\tau) r(\tau)d\tau \]

Therefore:

\[ \boxed{ \nabla_\theta J(\theta) = \mathbb{E}_{\tau\sim p_\theta} \left[ \nabla_\theta\log p_\theta(\tau)r(\tau) \right] } \]

This is the fundamental Policy Gradient Theorem in its trajectory-level REINFORCE form.

### 2.3 Simplifying the trajectory gradient

Recall:

\[ p_\theta(\tau) = p(s_1) \prod_{t=1}^{H} \pi_\theta(a_t|s_t) p(s_{t+1}|s_t,a_t) \]

Take the logarithm:

\[ \log p_\theta(\tau) = \log p(s_1) + \sum_{t=1}^{H} \left[ \log\pi_\theta(a_t|s_t) + \log p(s_{t+1}|s_t,a_t) \right] \]

Differentiate with respect to \(\theta\).

Since the initial state distribution and environment transition dynamics do not depend on policy parameters:

\[ \nabla_\theta\log p(s_1)=0 \]

\[ \nabla_\theta\log p(s_{t+1}|s_t,a_t)=0 \]

Only the policy term remains:

\[ \boxed{ \nabla_\theta\log p_\theta(\tau) = \sum_{t=1}^{H} \nabla_\theta\log\pi_\theta(a_t|s_t) } \]

Substituting into the policy gradient,
The **REINFORCE gradient estimator** is:
\[
\nabla_\theta J(\theta)
=\
\mathbb E_{\tau\sim p_\theta}
\left[
\underbrace{
\sum_{t=1}^{H}\nabla_\theta\log\pi_\theta(a_t|s_t)
}_{\text{Sum of policy gradients}}
\underbrace{
\sum_{t=1}^{H}r(s_t,a_t)
}_{\text{Total episode reward}}
\right]
\]
**Interpretation:**
- If an episode has a high return, reinforce the actions that produced it.
- If an episode has a low return, reduce the probability of the sampled actions, in expectation.
- Repeat this process over many episodes.





### 2.4 REINFORCE algorithm

We cannot calculate the expectation analytically in most practical environments. Instead, we estimate it using sampled trajectories.

REINFORCE: Training procedure

1. Generate trajectories

   Execute the current policy and collect \(N\) trajectories:

   \[ \\{\tau^{(1)},\ldots,\tau^{(N)}\\} \]
2. Estimate the policy gradient

   \[ \hat g = \frac{1}{N}\sum_{i=1}^{N} \left(\sum_t\nabla_\theta\log\pi_\theta(a_t^{(i)}|s_t^{(i)})\right) R^{(i)} \]

   where \(R^{(i)}=\sum_t r_t^{(i)}\).
3. Update policy parameters

   \[ \boxed{ \theta\leftarrow\theta+\alpha\hat g } \]

   \(\alpha\) is the learning rate.
4. Repeat

   Run the updated policy again and collect new trajectories.

Important: This is gradient ascent because we want to maximize expected reward.





Let's define:
\[
g_t=\nabla_\theta\log\pi_\theta(a_t|s_t)
\]

\[
R(\tau)=\sum_{t=1}^{H}r_t
\]

Then:
\[
\nabla_\theta J(\theta)
=\
\mathbb E_\tau
\left[
\sum_{t=1}^{H}g_t R(\tau)
\right]
\]

So yes, every timestep's policy gradient is multiplied by the same total episode reward.

## 3. Part 2 — Understanding Policy Gradients

### 3.1 Relationship with Maximum Likelihood Estimation (MLE)

This is one of the most important conceptual connections in the lecture.

Compare the two objectives:

Maximum Likelihood:

\[ \nabla_\theta J_{ML}(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{H} \nabla_\theta \log\pi_\theta(a_t^{(i)}|s_t^{(i)}) \]

Policy Gradient:

\[ \nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \left( \sum_t\nabla_\theta \log\pi_\theta(a_t^{(i)}|s_t^{(i)}) \right) R^{(i)} \]

The difference is the reward multiplier \(R^{(i)}\).

| Maximum Likelihood                                               | Policy Gradient                      |
| ---------------------------------------------------------------- | ------------------------------------ |
| Learns from demonstrated actions                                 | Learns from sampled actions          |
| Every training example contributes equally (apart from its loss) | Contributions are weighted by return |
| Maximizes data likelihood                                        | Maximizes expected reward            |
| No reward signal required                                        | Requires reward feedback             |

Intuition:

Imagine a self-driving car:

- It observes a road and chooses an acceleration action.
- If the resulting trajectory receives a high reward, the probability of the sampled actions should increase.
- If it receives a low reward, their probability should decrease.

This is essentially reward-weighted maximum likelihood.

### 3.2 Gaussian policies

The lecture gives an example of a continuous action policy.

#### 1. Start with the Gaussian policy
In reinforcement learning, an agent often needs to produce continuous actions rather than discrete actions.

For example, a robot might need to decide:
- How much force to apply.
- How fast to move.
- What steering angle to use.
A neural network predicts the mean action:
\[
\mu_\theta=f_\theta(s_t)
\]

But instead of always selecting this exact action, we sample from a Gaussian distribution.
A Gaussian policy can be defined as:
\[
\boxed{
a_t\sim\mathcal N(\mu_\theta,\Sigma)
}
\]

\[ \pi_\theta(a_t|s_t) = \mathcal N(f_\theta(s_t),\Sigma) \]

where:
- \(\mu_\theta=f_\theta(s_t)\): Mean predicted by the neural network.
- \(\Sigma\): Action covariance matrix.
- \(a_t\): Sampled continuous action.

**Why use a Gaussian distribution instead of directly using the network output?**

Because we want the agent to explore different actions rather than always selecting the same action.

For example, suppose the network predicts:
\[
\mu_\theta=2.0
\]

and the standard deviation is:
\[
\sigma=0.5
\]

The sampled actions might be:
\[
1.8,\quad 2.3,\quad 1.6,\quad 2.1
\]

This stochasticity allows the agent to **explore different behaviors**.



#### 2. Deriving the log probability of a Gaussian

**2.1 Start with the univariate Gaussian distribution**

Let's first consider a single continuous action.

The probability density function of a Gaussian distribution is:
\[
\boxed{ \
\pi_\theta(a|s)  \
= \
\frac{1}{\sqrt{2\pi\sigma^2}}
\exp\left(
-\frac{(a-\mu_\theta)^2}{2\sigma^2}
\right)
}
\]

where:
\[
\mu_\theta=f_\theta(s)
\]

Let's examine its two components.

Component 1: Normalization constant
\[
\frac{1}{\sqrt{2\pi\sigma^2}}
\]

This ensures that the total probability density integrates to 1.

Component 2: Exponential term
\[
\exp\left(
-\frac{(a-\mu_\theta)^2}{2\sigma^2}
\right)
\]

This determines how likely an action is relative to the Gaussian distribution.

Notice:
- If \(a\) is close to \(\mu_\theta\), the probability density is high.
- If \(a\) is far from \(\mu_\theta\), the probability density is low.


**2.2 Take the logarithm**


Our objective in Policy Gradient is to calculate:
\[
\log\pi_\theta(a|s)
\]

Substitute the Gaussian density:
\[
\log\pi_\theta(a|s)
= \
\log\left[
\frac{1}{\sqrt{2\pi\sigma^2}}
\exp\left(
-\frac{(a-\mu_\theta)^2}{2\sigma^2}
\right)
\right]
\]

Apply two logarithm properties:
\[
\log(xy)=\log x+\log y
\]

and:
\[
\log(e^x)=x
\]

Therefore:
\[
\begin{aligned}
\log\pi_\theta(a|s)
={}& \
\log\left(\frac{1}{\sqrt{2\pi\sigma^2}}\right)\\
&+
\log\left[
\exp\left(
-\frac{(a-\mu_\theta)^2}{2\sigma^2}
\right)
\right]
\end{aligned}
\]

Simplify the first term:
\[
\log\left(\frac{1}{\sqrt{2\pi\sigma^2}}\right)  = -\frac12\log(2\pi\sigma^2)
\]

Simplify the second term:
\[
\log\left[
\exp\left(
-\frac{(a-\mu_\theta)^2}{2\sigma^2}
\right)
\right]
= \
-\frac{(a-\mu_\theta)^2}{2\sigma^2}
\]

Combining them:
\[
\boxed{
\log\pi_\theta(a|s)
= \
-\frac12\log(2\pi\sigma^2)
-\frac{(a-\mu_\theta)^2}{2\sigma^2}
}
\]

Since the covariance (or variance in this scalar case) is fixed, the first term does not depend on \(\theta\).

We can therefore group it into a constant \(C\):
\[
\boxed{
\log\pi_\theta(a|s)
= \
-\frac{(a-\mu_\theta)^2}{2\sigma^2}+C
}
\]

**The key intuition:** Maximizing the log probability of an action is equivalent to minimizing its squared distance from the predicted mean, weighted by the inverse variance.


#### 3. Extend from a scalar action to a vector action
In real-world continuous-control problems, an action usually has multiple dimensions.

For example:
\[
a= 
\begin{bmatrix}
a_1\\
a_2\\
a_3
\end{bmatrix}
= \
\begin{bmatrix}
\text{forward velocity}\\
\text{steering angle}\\
\text{vertical movement}
\end{bmatrix}
\]

The Gaussian policy becomes a multivariate Gaussian:
\[
a\sim\mathcal N(\mu_\theta,\Sigma)
\]

where:
\[
\mu_\theta=
\begin{bmatrix}
\mu_1\\
\mu_2\\
\vdots\\
\mu_d
\end{bmatrix}
\]

and \(\Sigma\) is a \(d\times d\) covariance matrix.

**3.1 Multivariate Gaussian probability density**

The probability density function is:
\[
\boxed{
\pi_\theta(a|s)
= \
\frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}
\exp\left(
-\frac12
(a-\mu_\theta)^T
\Sigma^{-1}
(a-\mu_\theta)
\right)
}
\]

Let's understand the new mathematical components.
Symbol	Meaning
- \(d\)	Dimension of the action vector
- \(\mu_\theta\)	Mean action vector
- \(\Sigma\)	Covariance matrix
- \(|\Sigma|\)	Determinant of covariance matrix
- \(\Sigma^{-1}\)	Inverse covariance matrix
- \(T\)	Matrix transpose

The most important part is:
\[
(a-\mu_\theta)^T
\Sigma^{-1}
(a-\mu_\theta)
\]

This is called the **Mahalanobis distance squared**.

It measures how far the sampled action is from the mean, taking the covariance structure into account.

If the covariance matrix is diagonal:
\[
\Sigma= \
\begin{bmatrix}
\sigma_1^2&0&0\\
0&\sigma_2^2&0\\
0&0&\sigma_3^2
\end{bmatrix}
\]

then:
\[
\Sigma^{-1}= \
\begin{bmatrix}
1/\sigma_1^2&0&0\\
0&1/\sigma_2^2&0\\
0&0&1/\sigma_3^2
\end{bmatrix}
\]

Consequently:
\[
\begin{aligned}
&(a-\mu_\theta)^T\Sigma^{-1}(a-\mu_\theta)\\
&= \
\sum_{i=1}^{d}
\frac{(a_i-\mu_i)^2}{\sigma_i^2}
\end{aligned}
\]

Each action dimension has its own variance.


**3.2 Take the logarithm**
Starting with:
\[
\pi_\theta(a|s)
= \
\frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}
\exp\left(
-\frac12
(a-\mu_\theta)^T
\Sigma^{-1}
(a-\mu_\theta)
\right)
\]

Take the logarithm:
\[
\begin{aligned}
\log\pi_\theta(a|s)
={}& \
\log\left(
\frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}
\right)\\
&+
\log\left[
\exp\left(
-\frac12
(a-\mu_\theta)^T
\Sigma^{-1}
(a-\mu_\theta)
\right)
\right]
\end{aligned}
\]

Simplifying:
\[
\begin{aligned}
\log\pi_\theta(a|s)
={}&
-\frac d2\log(2\pi)
-\frac12\log|\Sigma|\\
&-\frac12
(a-\mu_\theta)^T
\Sigma^{-1}
(a-\mu_\theta)
\end{aligned}
\]

Since \(\Sigma\) is fixed, the first two terms are constants with respect to \(\theta\).

Therefore:
\[
\boxed{
\log\pi_\theta(a|s)
= \
-\frac12
(a-\mu_\theta)^T
\Sigma^{-1}
(a-\mu_\theta)+C
}
\]

This is equivalent to the lecture's notation:
\[
\boxed{
\log\pi_\theta(a|s)
= \
-\frac12
\|f_\theta(s)-a\|_{\Sigma^{-1}}^2+C
}
\]

Here, we define the weighted norm as:
\[
\|x\|_{\Sigma^{-1}}^2
= \
x^T\Sigma^{-1}x
\]

A notation clarification: Some textbooks use \(\|x\|_\Sigma^2\) to mean \(x^T\Sigma^{-1}x\), while others use the subscript to denote the matrix directly inside the quadratic form. The explicit matrix expression is always less ambiguous.



#### 4. Deriving the gradient with respect to \(\theta\)
Now comes the most important part for understanding Policy Gradients.

We want:
\[
\nabla_\theta\log\pi_\theta(a|s)
\]

We already derived:
\[
\log\pi_\theta(a|s)
=\
-\frac12
(a-\mu_\theta)^T
\Sigma^{-1}
(a-\mu_\theta)+C
\]

Remember:
\[
\mu_\theta=f_\theta(s)
\]

The action \(a\), state \(s\), and covariance \(\Sigma\) are treated as constants when calculating this gradient.

The only thing depending on \(\theta\) is:
\[
\mu_\theta=f_\theta(s)
\]

Let's derive it in two stages.
**4.1 Stage 1: Differentiate with respect to the mean \(\mu_\theta\)**
First, temporarily ignore the neural network.

Let:
\[
L(\mu)
=\
-\frac12(a-\mu)^T\Sigma^{-1}(a-\mu)
\]

We want:
\[
\nabla_\mu L(\mu)
\]

To simplify the notation, define:
\[
x=a-\mu
\]

Then:
\[
L(\mu)=-\frac12x^T\Sigma^{-1}x
\]

We need the derivative of a quadratic form.

A useful matrix calculus identity is:
\[
\boxed{
\nabla_x(x^TAx)=(A+A^T)x
}
\]

When \(A\) is symmetric:
\[
\nabla_x(x^TAx)=2Ax
\]

The covariance matrix is symmetric, and so is its inverse:
\[
\Sigma^{-1}=(\Sigma^{-1})^T
\]

Therefore:
\[
\nabla_x(x^T\Sigma^{-1}x)
=\
2\Sigma^{-1}x
\]

But remember:
\[
x=a-\mu
\]

Therefore:
\[
\frac{\partial x}{\partial\mu}=-I
\]

Applying the chain rule:
\[
\begin{aligned}
\nabla_\mu L
&=
-\frac12
\cdot 2\Sigma^{-1}x
\cdot(-I)\\
&=
\Sigma^{-1}x
\end{aligned}
\]

Substitute \(x=a-\mu\):
\[
\boxed{
\nabla_\mu L
=\
\Sigma^{-1}(a-\mu)
}
\]

Equivalently:
\[
\boxed{
\nabla_\mu L
=\
-\Sigma^{-1}(\mu-a)
}
\]

This is the key intermediate result.

Interpretation: The gradient with respect to the mean points from the predicted mean toward the sampled action.
Geometric intuition: One-dimensional Gaussian

Illustrative example: the sampled action is to the right of the mean, so the log-probability gradient with respect to the mean points to the right.

**4.2 Stage 2: Apply the chain rule to the neural network**
Now remember that the mean is predicted by the neural network:
\[
\mu_\theta=f_\theta(s)
\]

We already know:
\[
\nabla_\mu L
=\
\Sigma^{-1}(a-\mu)
\]

But we need the gradient with respect to network parameters \(\theta\).

Apply the chain rule:
\[
\boxed{
\nabla_\theta L
=\
\left(\frac{\partial\mu_\theta}{\partial\theta}\right)^T
\nabla_\mu L
}
\]

Substitute our previous result:
\[
\nabla_\theta L
=\
\left(\frac{\partial f_\theta(s)}{\partial\theta}\right)^T
\Sigma^{-1}(a-f_\theta(s))
\]

Therefore:
\[
\boxed{
\nabla_\theta\log\pi_\theta(a|s)
=\
J_\theta^T\Sigma^{-1}(a-f_\theta(s))
}
\]

where:
\[
J_\theta
=\
\frac{\partial f_\theta(s)}{\partial\theta}
\]

is the Jacobian of the neural network's mean output with respect to its parameters.

Equivalently:
\[
\boxed{
\nabla_\theta\log\pi_\theta(a|s)
=\
-J_\theta^T\Sigma^{-1}(f_\theta(s)-a)
}
\]

This is the same result as the equation in your lecture, expressed using an explicit Jacobian and column-vector convention.

One important notation detail: If the lecture uses row-vector gradients, it may write the multiplication in the opposite order:
\[
-\Sigma^{-1}(f_\theta(s)-a)\frac{df}{d\theta}
\]

The underlying chain rule is identical; the matrix orientation differs.


**5. What does this gradient actually tell us?**
Let's connect the mathematics to the behavior of the neural network.

We derived:
\[
\nabla_\theta\log\pi_\theta(a|s)
=\
J_\theta^T\Sigma^{-1}(a-\mu_\theta)
\]

There are three important components:
Component	Role
- \(a-\mu_\theta\)	Difference between sampled action and predicted mean
- \(\Sigma^{-1}\)	Scales the difference according to uncertainty
- \(J_\theta^T\)	Backpropagates the action-space gradient into network parameters

**Think of it as two stages:**
Backpropagation through a Gaussian policy
Sampled action and predicted mean : \(a-\mu_\theta\)


Covariance weighting : \(\Sigma^{-1}(a-\mu_\theta)\)


Neural network backpropagation: \(J_\theta^T\Sigma^{-1}(a-\mu_\theta)\)


Policy parameter gradient : \(\nabla_\theta\log\pi_\theta(a|s)\)


**5.1 Why does this matter for REINFORCE?**
Remember the REINFORCE gradient:
\[
\nabla_\theta J(\theta)
=\
\mathbb E_\tau
\left[
\sum_t
\nabla_\theta\log\pi_\theta(a_t|s_t)
R_t
\right]
\]

Substitute the Gaussian policy gradient:
\[
\boxed{
\nabla_\theta J(\theta)
=\
\mathbb E_\tau
\left[
\sum_t
J_{\theta,t}^T
\Sigma^{-1}
(a_t-f_\theta(s_t))
R_t
\right]
}
\]

This gives us a very intuitive learning mechanism:
- If \(R_t\) is positive, gradient ascent tends to move the predicted mean toward the sampled action.
- If \(R_t\) is negative, gradient ascent tends to move the predicted mean away from the sampled action.
- The covariance determines how strongly different action deviations influence the gradient.
This is exactly the idea behind reward-weighted action learning.

Notice that the network does not simply learn to reproduce every sampled action. It learns to increase the probability of actions associated with better outcomes.


**6. A numerical example**
Let's simplify to a one-dimensional Gaussian policy.

Assume:
\[
\mu_\theta=f_\theta(s)=2
\]

\[
\sigma^2=0.25
\]

The agent samples:
\[
a=3
\]

The gradient with respect to the mean is:
\[
\frac{\partial\log\pi(a|s)}{\partial\mu}
=\
\frac{a-\mu}{\sigma^2}
\]

Substitute:
\[
=\
\frac{3-2}{0.25}
=4
\]

Case A: Positive reward
\[
R=2
\]

Policy gradient with respect to the mean:
\[
\frac{\partial J}{\partial\mu}=4\times2=8
\]

Move mean toward sampled action
Gradient ascent increases the mean, making actions around 3 more likely.

Case B: Negative reward
\[
R=-2
\]

\[
\frac{\partial J}{\partial\mu}=4\times(-2)=-8
\]

Move mean away from sampled action
Gradient ascent decreases the mean, making actions around 3 less likely.

This example assumes we are directly optimizing the mean. With a neural network, the gradient is propagated through its Jacobian to update the actual network parameters.


**7. Practical PyTorch implementation**
Here is how these equations translate into actual code.
```python
import torch
import torch.nn as nn
from torch.distributions import Normal

class GaussianPolicy(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.mean_network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

        # Fixed standard deviation for simplicity
        self.log_std = nn.Parameter(
            torch.zeros(action_dim),
            requires_grad=False
        )

    def forward(self, state):
        mean = self.mean_network(state)
        std = self.log_std.exp()

        return Normal(mean, std)


policy = GaussianPolicy(state_dim=4, action_dim=2)

state = torch.randn(4)

# 1. Generate Gaussian distribution
distribution = policy(state)

# 2. Sample continuous action
action = distribution.sample()

# 3. Calculate log probability
log_prob = distribution.log_prob(action).sum()

# 4. Construct policy gradient loss
advantage = torch.tensor(2.0)

loss = -log_prob * advantage

# 5. Backpropagation
loss.backward()
```


Notice the important relationship:
```python
log_prob = distribution.log_prob(action).sum()
loss = -log_prob * advantage
```



This is precisely the implementation of:
\[
L(\theta)
=\
-\log\pi_\theta(a|s)A(s,a)
\]

We minimize this loss using gradient descent, which is equivalent to maximizing the policy objective.

In practice, Normal handles the Gaussian probability calculation, and PyTorch's autograd automatically performs the chain rule through the neural network.



**8. Key takeaways**
Let's consolidate the mathematical derivation.

| Step                            | Mathematical result                             | What it means                            |
| ------------------------------- | ----------------------------------------------- | ---------------------------------------- |
| 1. Gaussian PDF                 | \(\mathcal N(\mu_\theta,\Sigma)\)            | Model continuous action probabilities    |
| 2. Take logarithm               | Negative quadratic + constant                   | Convert probability into log probability |
| 3. Differentiate w\.r.t. mean   | \(\Sigma^{-1}(a-\mu)\)                        | Calculate how the mean should move       |
| 4. Apply chain rule             | \(J_\theta^T\Sigma^{-1}(a-\mu)\)             | Backpropagate into network parameters    |
| 5. Multiply by reward/advantage | \(A(s,a)\nabla_\theta\log\pi_\theta(a\|s)\) | Reinforce or discourage sampled actions  |

One additional point: we assumed a fixed covariance matrix. If the neural network also learns \(\Sigma_\theta\), the gradient must include derivatives of the covariance and normalization term. This is common in modern continuous-control algorithms.

**The most important conceptual connection:**

A Gaussian policy converts continuous action selection into a probability distribution. The log-probability gradient tells us how to change that distribution, while the reward or advantage tells us whether that change should be encouraged or discouraged.

That is how Policy Gradient learns continuous control directly from trial and error.

### 3.3 What does Policy Gradient actually do?

The instructor summarizes it on slide 12:

- Good stuff is made more likely.
- Bad stuff is made less likely.
- It formalizes trial-and-error learning.

This is the core intuition behind REINFORCE.

### 3.4 Partial observability

On slide 13, the lecture extends Policy Gradients to partially observable environments.

Instead of conditioning on the true state:

\[ \pi_\theta(a_t|s_t) \]

the policy can condition on the observation:

\[ \pi_\theta(a_t|o_t) \]

The important observation from the slide:

The Markov property is not actually used in the derivation.

Therefore, Policy Gradient can be applied to partially observed MDPs without modifying the basic gradient formula.

A recurrent policy can also use historical observations when a single observation is insufficient.

## 4. Part 3 — Variance Reduction

This is a particularly important section because high variance is one of the main weaknesses of basic REINFORCE.

### 4.1 The problem: High variance

Consider the chess example on slide 14.

Suppose:

- Winning reward = +1.
- Losing reward = -1.


**What we want:**
positive multipliers on good moves, negative multipliers on bad moves

**What we get:**
- positive multipliers on lucky starts, negative multipliers on unlucky starts

- negative multipliers on good moves when you made a mistake later
- positive multipliers on bad moves when your opponent randomly made a mistake later
You make a good move, but later your opponent makes an excellent move and you lose.

The algorithm may assign a negative multiplier to your earlier good move.

Conversely, you make a bad move, but your opponent randomly makes a mistake, and you win.

The algorithm may assign a positive multiplier to your bad move.

This creates noisy gradient estimates.

| Situation                  | What REINFORCE observes | Problem                                 |
| -------------------------- | ----------------------- | --------------------------------------- |
| Good move, later lose      | Negative reward         | Good move may be penalized              |
| Bad move, later win        | Positive reward         | Bad move may be reinforced              |
| Lucky initial conditions   | Positive return         | Luck may be mistaken for good decisions |
| Unlucky initial conditions | Negative return         | Good decisions may be penalized         |

These effects average out with enough samples, but potentially require a very large number of samples.

This is called **high variance**.

### 4.2 Baselines

#### A. Constant baseline	\(b\)
The first variance-reduction technique introduced is the baseline.

Instead of multiplying the policy gradient by the raw return:

\[ \nabla_\theta J(\theta) = \mathbb E[ \nabla_\theta\log\pi_\theta(\tau)R(\tau) ] \]

We subtract a baseline \(b\):

\[ \boxed{ \nabla_\theta J(\theta) = \mathbb E[ \nabla_\theta\log\pi_\theta(\tau) (R(\tau)-b) ] } \]

where
\[ b=\frac{1}{N}\sum_{i=1}^{N}R^{(i)} \]
using average reward as a simple baseline

**Why is this valid?**

The lecture uses the following identity:

\[ \mathbb E[ \nabla_\theta\log p_\theta(\tau) ]=0 \]

Proof:

\[ \begin{aligned} \mathbb E[ \nabla_\theta\log p_\theta(\tau)b] 
&= \int p_\theta(\tau) \nabla_\theta\log p_\theta(\tau)bd\tau\\\ 
&= \int\nabla_\theta p_\theta(\tau)bd\tau\\\ 
&= b\nabla_\theta\int p_\theta(\tau)d\tau\\\ 
&= b\nabla_\theta 1\\\ 
&=0 \end{aligned} \]


Therefore:

\[ \begin{aligned} &\mathbb E[ \nabla_\theta\log p_\theta(\tau)(R(\tau)-b) ]\\\ &= \mathbb E[ \nabla_\theta\log p_\theta(\tau)R(\tau) ] - b\underbrace{\mathbb E[ \nabla_\theta\log p_\theta(\tau) ]}_{0} \end{aligned} \]

The expected gradient remains unchanged.

The key point is that in this derivation, \(b\) is treated as a constant with respect to the trajectory \(\tau\). It is not the return \(R(\tau)\), nor is it a function of the trajectory.

Let's distinguish the two quantities:
- \(R(\tau)\): the return, which depends on the sampled trajectory.
- \(b\): the baseline, which is a fixed scalar in this derivation.
For example, suppose we collect 100 trajectories and calculate their average return:
\[
b = \frac{1}{100}\sum_{i=1}^{100}R^{(i)} = 25.6
\]

Once calculated, \(b=25.6\) is simply a number. It does not change depending on which trajectory \(\tau\) we integrate over.

**Key property**

&#x20;Subtracting a suitable baseline reduces variance without introducing bias.


The instructor also points out that average reward is not necessarily the optimal baseline, but is a pretty good one.


----

**One subtle implementation detail: batch-average baseline**
Your lecture defines:
\[
b=\frac{1}{N}\sum_{i=1}^{N}R^{(i)}
\]

This is a practical estimate of the average return. Strictly speaking, when this baseline is calculated from the same batch of trajectories used to calculate the gradient, it is not independent of each individual trajectory's return.

For a finite batch, including trajectory \(i\)'s own return in its baseline can introduce a small bias. A leave-one-out baseline avoids this particular issue:
\[
b_{-i}=\frac{1}{N-1}\sum_{j\ne i}R^{(j)}
\]

In practice, batch-average baselines are nevertheless commonly used as a simple variance-reduction technique.

**The key conceptual distinction:**
- A constant baseline can be moved outside the expectation because it does not depend on the sampled trajectory.
- A state-dependent baseline cannot generally be moved outside the expectation, but its contribution is still zero by conditioning on the state.
- The deeper principle is that the expected score function is zero:
\[
\boxed{
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
[\nabla_\theta\log\pi_\theta(a\mid s)]=0
}
\]

This identity is fundamental to understanding not only REINFORCE, but also Actor-Critic and PPO.


why 
- subtracting a baseline is unbiased in expectation!
- subtracting a baseline can reduce the variance? 
- average reward is not the best baseline, but it’s pretty good!


These three statements are closely connected, but they describe three different things:

1. **Unbiasedness:** Why does subtracting a baseline preserve the expected policy gradient?
2. **Variance reduction:** Why does subtracting a baseline make the gradient estimate more stable?
3. **Baseline quality:** Why is average reward useful, even though it is not mathematically optimal?

Let's derive each from first principles.

---


##### Why is subtracting a baseline unbiased?

**Step 1: Start with the REINFORCE gradient**

For simplicity, define the trajectory score function:

\[ g(\tau)=\nabla_\theta\log p_\theta(\tau) \]

The policy gradient is:

\[ \nabla_\theta J(\theta) = \mathbb E_\tau[g(\tau)R(\tau)] \]

We want to replace the raw return \(R(\tau)\) with:

\[ R(\tau)-b \]

The resulting estimator is:

\[ \hat g_b=g(\tau)(R(\tau)-b) \]

The question is: does this change the expected gradient?

**Step 2: Calculate its expectation**

\[ \begin{aligned} \mathbb E[\hat g_b] &=\mathbb E[g(\tau)(R(\tau)-b)]\\ &=\mathbb E[g(\tau)R(\tau)] -b\mathbb E[g(\tau)] \end{aligned} \]

Recall the score-function identity we just derived:

\[ \mathbb E_\tau[\nabla_\theta\log p_\theta(\tau)]=0 \]

Therefore:

\[ \boxed{ \mathbb E[\hat g_b] = \mathbb E[g(\tau)R(\tau)] = \nabla_\theta J(\theta) } \]

Unbiased

The expected gradient is unchanged.

**Intuition**

Imagine that the policy generates 1,000 trajectories.

Some have high returns, some have low returns. Subtracting the same baseline from every return shifts all the returns by the same amount.

It changes the numerical values used to weight the gradient samples, but the expected contribution of that shift is zero.

**What changes and what stays the same?**

Raw return weighting

Original

\[ g(\tau)R(\tau) \]

Baseline-adjusted weighting

Same expectation

\[ g(\tau)(R(\tau)-b) \]

Individual gradient samples change, but their expected value remains the same.

---

##### Why can subtracting a baseline reduce variance?

This is the more interesting part.

Unbiasedness tells us that the average gradient is unchanged. But it says nothing about how much individual gradient estimates fluctuate.

Consider a simple example.

Suppose we have three trajectory returns:

\[ R=[10,\ 12,\ 14] \]

Their average is:

\[ b=12 \]

After subtracting the baseline:

\[ R-b=[-2,\ 0,\ 2] \]



The raw returns are all relatively large positive numbers. The baseline-adjusted returns are centered around zero.

Why is this useful?

Because policy gradients multiply the return by the score function:

\[ \hat g=g(\tau)R(\tau) \]

A large common component in the returns can contribute unnecessary fluctuation to the gradient estimates.

After subtracting the baseline:

\[ \hat g_b=g(\tau)(R(\tau)-b) \]

we remove that common component.

**A numerical example**

Let's simplify the score function to a scalar and suppose we have four trajectories:

| Trajectory | Score \(g\) | Return \(R\) | Raw gradient \(gR\) | Baseline gradient \(g(R-10)\) |
| ---------- | ------------- | -------------- | --------------------- | ------------------------------- |
| 1          | 1             | 9              | 9                     | -1                              |
| 2          | -1            | 11             | -11                   | -1                              |
| 3          | 1             | 11             | 11                    | 1                               |
| 4          | -1            | 9              | -9                    | 1                               |

Here:

\[ b=\frac{9+11+11+9}{4}=10 \]

Raw gradient estimates:

\[ [9,-11,11,-9] \]

Baseline-adjusted estimates:

\[ [-1,-1,1,1] \]

Both have the same sample mean:

\[ \bar g_{\text{raw}}=0 \]

\[ \bar g_{\text{baseline}}=0 \]

But their sample variances are very different:

\[ \operatorname{Var}(gR)= \frac{9^2+(-11)^2+11^2+(-9)^2}{4} =101 \]

\[ \operatorname{Var}(g(R-b))= \frac{(-1)^2+(-1)^2+1^2+1^2}{4} =1 \]

Variance reduced by 99%

This is an illustrative example, not a guarantee that every baseline reduces variance.

**The deeper mathematical explanation**

Let's derive the optimal constant baseline.

For simplicity, consider a scalar parameter and define:

\[ g=\nabla_\theta\log p_\theta(\tau) \]

We want to minimize:

\[ \operatorname{Var}(g(R-b)) \]

since \(Var(X) = E(X^2) - [E(X)]^2\)
and  \(b\) does not change the expected gradient, minimizing variance is equivalent to minimizing the second moment:

\[ \mathbb E[(g(R-b))^2] \]

Expand:

\[ \begin{aligned} \mathbb E[g^2(R-b)^2] &=\mathbb E[g^2(R^2-2bR+b^2)]\\ &=\mathbb E[g^2R^2] -2b\mathbb E[g^2R] +b^2\mathbb E[g^2] \end{aligned} \]

Differentiate with respect to \(b\):

\[ \frac{d}{db} \mathbb E[g^2(R-b)^2] = -2\mathbb E[g^2R]+2b\mathbb E[g^2] \]

Set the derivative to zero:

\[ -2\mathbb E[g^2R]+2b\mathbb E[g^2]=0 \]

Therefore:

\[ \boxed{ b^*=\frac{\mathbb E[g^2R]}{\mathbb E[g^2]} } \]

This is the optimal constant baseline for a scalar gradient estimator under this variance objective.

Notice something important:

\[ b^*\neq\mathbb E[R] \]

in general.

The optimal baseline depends not only on the return, but also on the magnitude of the score function.

For a vector-valued gradient, minimizing the sum of component variances gives:

\[ \boxed{ b^*= \frac{\mathbb E[\|g\|^2R]} {\mathbb E[\|g\|^2]} } \]

This is the corresponding optimal scalar baseline under the total squared-error objective.

##### Why is average reward not optimal, but still pretty good?**

The lecture uses:

\[ \boxed{ b=\frac{1}{N}\sum_{i=1}^{N}R^{(i)} } \]

This is the sample average return.

It is not necessarily the optimal baseline because, as we derived:

\[ b^*=\frac{\mathbb E[g^2R]}{\mathbb E[g^2]} \]

The optimal baseline gives more weight to trajectories with larger score-function magnitudes.

However, the average reward is still a useful approximation for several reasons.

**Reason 1: It centers the returns.**

Suppose returns are:

\[ R=[100,\ 105,\ 110,\ 115] \]

Without a baseline, all gradient samples are multiplied by relatively large positive numbers.

With the average baseline:

\[ b=107.5 \]

The adjusted returns become:

\[ R-b=[-7.5,\ -2.5,\ 2.5,\ 7.5] \]

This removes the common offset and often reduces unnecessary variation.

**Reason 2: It is computationally inexpensive.**

We only need to calculate:

\[ b=\operatorname{mean}(R) \]

No additional neural network, optimization procedure, or complex statistical estimation is required.

**Reason 3: It works reasonably well in practice.**

The optimal baseline requires estimating the relationship between the return and the squared magnitude of the score function. That is more complicated and may itself be noisy.

A simple average is often a good engineering trade-off.

----

#### B. State-dependent baseline	\(b(s_t)\)

**What if \(b\) is a function rather than a constant?**
This is an important distinction in reinforcement learning.

There are actually two common types of baselines:
Baseline	Definition	Can it move outside the integral?
- Constant baseline	\(b\)	 -> Yes
- State-dependent baseline	\(b(s_t)\)	-> Not generally

For example, Actor-Critic methods often use a state-dependent baseline:
\[
b(s_t)=V^\pi(s_t)
\]

Here, \(V^\pi(s_t)\) is the state-value function:
\[
V^\pi(s_t)=
\mathbb E_\pi[G_t\mid s_t]
\]

It depends on the current state, so it cannot simply be moved outside an integral over all trajectories.

However, we can still prove that it does not introduce bias, using a conditional expectation:
\[
\begin{aligned}
&\mathbb E_{s_t,a_t}
\left[
\nabla_\theta\log\pi_\theta(a_t\mid s_t)b(s_t)
\right]\\
&=
\mathbb E_{s_t}
\left[
b(s_t)
\mathbb E_{a_t\sim\pi_\theta(\cdot\mid s_t)}
[
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\mid s_t
]
\right]\\
&=0
\end{aligned}
\]

**Why is the inner expectation zero?**

\[
\begin{aligned}
&\mathbb E_{a_t\sim\pi_\theta(\cdot\mid s_t)}
[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\mid s_t]
\end{aligned}
\]

Given that we are currently in state \(s_t\), sample an action \(a_t\) according to the policy, calculate the gradient of its log probability, and take the expectation over all possible actions.

There are three important pieces:
Expression	Meaning
- \(s_t\)	: The current state, assumed fixed when calculating this expectation
- \(a_t\sim\pi_\theta(\cdot\mid s_t)\): Sample an action from the policy distribution conditioned on this state
- \(\nabla_\theta\log\pi_\theta(a_t\mid s_t)\): 	Calculate how the log probability of that action changes with policy parameters

The expectation averages this gradient over all possible actions, weighted by their probabilities.


For any fixed state \(s_t\):
\[
\begin{aligned}
&\mathbb E_{a_t\sim\pi_\theta(\cdot\mid s_t)}
[\nabla_\theta\log\pi_\theta(a_t\mid s_t)]\\
&=
\int \pi_\theta(a_t\mid s_t)
\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,da_t\\
&=\int\nabla_\theta\pi_\theta(a_t\mid s_t)\,da_t\\
&=\nabla_\theta\int\pi_\theta(a_t\mid s_t)\,da_t\\
&=\nabla_\theta 1\\
&=0
\end{aligned}
\]


**Why does the integral equal 1?**

Because, for a fixed state, the policy defines a probability distribution over all possible actions:
\[
\int\pi_\theta(a_t\mid s_t)\,da_t=1
\]

This is true regardless of the value of \(\theta\).
(For discrete action spaces, replace the integral with a summation.)


the outer expectation over states is different.
\[
\mathbb E_{s_t}
\left[
\underbrace{
\mathbb E_{a_t\sim\pi_\theta(\cdot\mid s_t)}
[
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\mid s_t
]}_{=0}
\right]=0
\]

The inner expectation is zero for every fixed state, so averaging it over states also gives zero.

This is the mathematical foundation that allows **Actor-Critic methods to use a learned value function as a baseline.**

**One important intuition to remember:**

The policy is a probability distribution whose probabilities always sum (or integrate) to 1.

Increasing the probability of some actions must be balanced by decreasing the probability of others. Consequently, the average score-function gradient over actions sampled from the policy is zero.

This is the mathematical reason a state-dependent baseline can reduce variance without introducing bias into the policy gradient.

----
##### Connection to Actor-Critic: A better baseline

There is another important development.

Instead of using one global average reward, we can use a state-dependent baseline:

\[ b(s_t)=V^\pi(s_t) \]

Remember:

\[ V^\pi(s_t)=\mathbb E_\pi[G_t\mid s_t] \]

It estimates the expected future return from the current state.

Then the policy gradient becomes:

\[ \boxed{ \nabla_\theta J(\theta) = \mathbb E_\pi \left[ \nabla_\theta\log\pi_\theta(a_t\mid s_t) \left(G_t-V^\pi(s_t)\right) \right] } \]

The quantity inside the parentheses is an estimate of the advantage:

\[ \hat A_t=G_t-V^\pi(s_t) \]

This has a more meaningful interpretation than subtracting one global average.

| Situation             | Interpretation       | Advantage |
| --------------------- | -------------------- | --------- |
| \(G_t>V^\pi(s_t)\)  | Better than expected | Positive  |
| \(G_t<V^\pi(s_t)\) | Worse than expected  | Negative  |
| \(G_t=V^\pi(s_t)\)  | Exactly as expected  | Zero      |

**Example: Same reward, different states**

Imagine an agent receives a reward of 10 in two different states.

**State A** **+5** : Expected return = 5 , Better than expected

**State B** **-10**: Expected return = 20, Worse than expected

Both received reward 10, but their advantages are different: \(10-5=5\) and \(10-20=-10\).

This is the central idea behind Actor-Critic:

- **Actor:** Learns the policy \(\pi_\theta(a\mid s)\).
- **Critic:** Learns the value function \(V^\pi(s)\), which provides a state-dependent baseline.

The critic helps the actor determine whether an action performed better or worse than expected.

**Summary: Three questions, three answers**

| Question                               | Answer                                                                                    |
| -------------------------------------- | ----------------------------------------------------------------------------------------- |
| Why is baseline subtraction unbiased?  | The expected score function is zero.                                                      |
| Why can it reduce variance?            | It removes a common component of the return that contributes noise to gradient estimates. |
| Why use average reward?                | It is simple, inexpensive, and often a reasonable approximation to the optimal baseline.  |
| What is a more sophisticated baseline? | A learned state-value function \(V^\pi(s)\), as used in Actor-Critic.                   |

The conceptual progression is:

**REINFORCE**

\[ \nabla_\theta\log\pi_\theta(a_t\mid s_t)G_t \]

**REINFORCE + Baseline**

\[ \nabla_\theta\log\pi_\theta(a_t\mid s_t)(G_t-b) \]

**Actor-Critic**

\[ \nabla_\theta\log\pi_\theta(a_t\mid s_t)(G_t-V^\pi(s_t)) \]

**Advantage-based Policy Optimization**

\[ \nabla_\theta\log\pi_\theta(a_t\mid s_t)\hat A_t \]

A foundation for A2C, A3C, PPO, and other policy-gradient algorithms.

**One important qualification:** A baseline is not guaranteed to reduce variance for every arbitrary choice of \(b\). The unbiasedness identity holds under the stated conditions, but variance reduction depends on choosing a suitable baseline.

**Knowledge check**

Suppose an agent is in a state where its expected return is 100.

It takes action A and obtains a return of 120. It takes action B and obtains a return of 80.

1. What are the advantages of A and B using \(V^\pi(s)=100\)?
2. Why is this potentially a better learning signal than using the raw returns 120 and 80?
3. If both actions have the same positive score-function gradient, what directions will their policy updates take?

Understanding these questions will make the transition from REINFORCE to Actor-Critic much more intuitive.



-----


### 4.3 Causality and Reward-to-Go

The second technique is based on causality.

The key principle:

> A policy action at time \(t'\) cannot affect a reward received at an earlier time \(t\), when \(t<t'\).

The REINFORCE gradient estimator is:
\[
\nabla_\theta J(\theta)
=\
\mathbb E_{\tau\sim p_\theta}
\left[
\underbrace{
\sum_{t=1}^{H}\nabla_\theta\log\pi_\theta(a_t|s_t)
}_{\text{Sum of policy gradients}}
\underbrace{
\sum_{t=1}^{H}r(s_t,a_t)
}_{\text{Total episode reward}}
\right]
\]

Let's define:
\[
g_t=\nabla_\theta\log\pi_\theta(a_t|s_t)
\]

\[
R(\tau)=\sum_{t=1}^{H}r_t
\]

Then:
\[
\nabla_\theta J(\theta)
=\
\mathbb E_\tau
\left[
\sum_{t=1}^{H}g_t R(\tau)
\right]
\]


Consider:

\[ \nabla_\theta\log\pi_\theta(a_t|s_t) \]

This gradient corresponds to the action taken at time \(t\).

It should only be weighted by rewards that occur at time \(t\) or later.

For the policy gradient at timestep \(t\), we can separate the rewards into three groups:
\[
R(\tau)
=\
\underbrace{\sum_{k=1}^{t-1}r_k}_{\text{Past rewards}}
+
\underbrace{r_t}_{\text{Current reward}}
+
\underbrace{\sum_{k=t+1}^{H}r_k}_{\text{Future rewards}}
\]



Now consider:
\[
g_t R(\tau)
\]

The key insight is:

**The action at timestep \(t\) cannot influence rewards received before timestep \(t\).**

Under the standard Markov policy and environment assumptions, the expected contribution of past rewards to the policy gradient at timestep \(t\) is zero.

Mathematically:
\[
\mathbb E[g_t r_k]=0,\qquad k<t
\]

Why?

Condition on the history up to state \(s_t\). The past reward \(r_k\) is already determined by that history, while:
\[
\mathbb E_{a_t\sim\pi_\theta}
[
\nabla_\theta\log\pi_\theta(a_t|s_t)
\mid s_t
]=0
\]

This is the score-function identity.

Therefore, we can remove past rewards without changing the expected gradient:
\[
\mathbb E[g_tR(\tau)]
=\
\mathbb E\left[
g_t\sum_{k=t}^{H}r_k
\right]
\]

----

Therefore, instead of using the entire trajectory return:

\[ R(\tau)=\sum_{t'=1}^{H}r(s_{t'},a_{t'}) \]

we use the reward-to-go:

\[ \boxed{ \hat Q_t = \sum_{t'=t}^{H}r(s_{t'},a_{t'}) } \]

The policy gradient becomes:

\[ \boxed{ \nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{H} \nabla_\theta\log\pi_\theta(a_t^{(i)}|s_t^{(i)}) \hat Q_t^{(i)} } \]

With a baseline:

\[ \boxed{ \nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{H} \nabla_\theta\log\pi_\theta(a_t^{(i)}|s_t^{(i)}) (\hat Q_t^{(i)}-b_t) } \]

Why is this better?

Imagine an agent making three decisions:

Action 1

Time 1

Can affect rewards at times 1, 2 and 3.

Action 2

Time 2

Can affect rewards at times 2 and 3, but not time 1.

Action 3

Time 3

Can affect rewards at time 3 only.

This removes irrelevant past rewards from the gradient calculation.

Important distinction:

- Baseline: Removes reward variation that is not informative about action quality.
- Reward-to-go: Removes rewards that an action could not have caused.

Both reduce variance while preserving the expected policy gradient.

## 5. Part 4 — Practical Implementation

How can we compute policy gradients with automatic differentiation ?

we need a graph such that its gradient is the policy gradient?

### Supervised learning: Gradient decent vs Policy Gradient

The best way to understand this is to start from something you already know: **ordinary supervised classification with PyTorch**.

The key insight is:

> Policy Gradient does not require us to derive the neural network's gradients manually. We can reuse the same machinery as classification: calculate the log-probability of a selected class, construct a scalar objective, and let `autograd` compute its gradient.

The difference is that in supervised learning, the correct class is provided by the training dataset. In Policy Gradient, the action is sampled by the agent, and its return or advantage determines how strongly we reinforce that action.

Let's derive the entire connection.

#### 1. Start with a classic classification problem

Imagine building a classifier to recognize handwritten digits.

Given an input image \(x\), the neural network predicts the probability of each class:

\[ \pi_\theta(y\mid x) \]

For example, suppose there are three classes:

\[ \pi_\theta(y\mid x)= \begin{bmatrix} 0.1 & 0.7 & 0.2 \end{bmatrix} \]

This means:

- \(P(y=0\mid x)=0.1\)
- \(P(y=1\mid x)=0.7\)
- \(P(y=2\mid x)=0.2\)

The network is parameterized by \(\theta\), which represents all its trainable weights and biases.

**1.1 From logits to probabilities**

A neural network usually produces **logits** rather than probabilities directly:

\[ z=f_\theta(x) \]

For three classes:

\[ z= \begin{bmatrix} z_0 & z_1 & z_2 \end{bmatrix} \]

We convert logits into probabilities using softmax:
(**Logits** are raw scores produced by a neural network. 
**Probabilities** are normalized values derived from those scores.)

\[ \boxed{ P(y=k\mid x)= \frac{e^{z_k}}{\sum_{j=0}^{K-1}e^{z_j}} } \]

This guarantees:

\[ \sum_{k=0}^{K-1}P(y=k\mid x)=1 \]

The output is therefore a categorical probability distribution.

**1.2 From classification to maximum likelihood estimation**

Suppose our training dataset contains \(N\) labeled examples:

\[ \mathcal D=\{(x_i,y_i)\}_{i=1}^{N} \]

We want the model to assign high probability to the correct label.

For one example:

\[ P(y_i\mid x_i;\theta) \]

Assuming examples are independent, the likelihood of the entire dataset is:

\[ L(\theta)= \prod_{i=1}^{N}P(y_i\mid x_i;\theta) \]

We want to maximize this likelihood:

\[ \theta^*=\arg\max_\theta L(\theta) \]

Products are inconvenient for optimization, so we take logarithms:

\[ \begin{aligned} \log L(\theta) &=\log\prod_{i=1}^{N}P(y_i\mid x_i;\theta)\\ &=\sum_{i=1}^{N}\log P(y_i\mid x_i;\theta) \end{aligned} \]

This gives the maximum-likelihood objective:

\[ \boxed{ J_{ML}(\theta)= \frac{1}{N}\sum_{i=1}^{N} \log P(y_i\mid x_i;\theta) } \]

We maximize this objective.

However, PyTorch optimizers conventionally minimize a loss, so we negate it:

\[ \boxed{ L_{CE}(\theta)= -\frac{1}{N}\sum_{i=1}^{N} \log P(y_i\mid x_i;\theta) } \]

This is the familiar **negative log-likelihood (NLL)**, also called **cross-entropy loss** when the target is represented as a one-hot distribution.

**1.3 A concrete numerical example**

Suppose the correct class is class 1:

\[ y=1 \]

The network predicts:

\[ P(y\mid x)=[0.1,0.7,0.2] \]

The loss is:

\[ L=-\log(0.7)\approx0.357 \]

Now suppose the network predicts:

\[ P(y\mid x)=[0.1,0.2,0.7] \]

The correct class still has label 1, but its predicted probability is only 0.2:

\[ L=-\log(0.2)\approx1.609 \]

The second prediction receives a larger loss.

**The optimization objective is to increase the probability assigned to the correct class.**

#### 2. Implement classification with PyTorch

Let's implement the mathematical process.

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Example dataset
states = torch.randn(5, 4)       # 5 samples, 4 input features
labels = torch.tensor([0, 1, 1, 0, 1])  # class indices

# A simple classifier
policy = nn.Sequential(
    nn.Linear(4, 64),
    nn.Tanh(),
    nn.Linear(64, 2)
)

optimizer = optim.Adam(policy.parameters(), lr=1e-3)

# Forward pass: calculate logits
logits = policy(states)  # [5, 2]

# Cross-entropy loss
loss = nn.functional.cross_entropy(logits, labels)

# Backpropagation
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

Let's connect each line to the mathematics:

| PyTorch                         | Mathematical meaning                   |
| ------------------------------- | -------------------------------------- |
| `policy(states)`                | \(f_\theta(x)\), logits             |
| `cross_entropy(logits, labels)` | Negative log-likelihood                |
| `loss.backward()`               | Calculate \(\nabla_\theta L_{CE}\) |
| `optimizer.step()`              | Update parameters to minimize loss     |

Notice something important:

**We never explicitly calculate the gradient of each network weight.**

PyTorch builds a computational graph during the forward pass. `backward()` applies the chain rule through that graph to calculate the gradients.

This is exactly the mechanism we will reuse for Policy Gradient.

#### 3. classification vs  policy learning

Let's move from supervised learning to CartPole.

The architecture can be almost identical.

| Supervised classification              | CartPole Policy Gradient                                    |
| -------------------------------------- | ----------------------------------------------------------- |
| Input: image or feature vector \(x\) | Input: state \(s_t\)                                      |
| Output: class probabilities            | Output: action probabilities                                |
| Label: correct class \(y\)           | Action: sampled action \(a_t\)                            |
| Model: classifier                      | Model: policy \(\pi_\theta(a\mid s)\)                    |
| Loss: negative log-likelihood          | Loss: negative log-probability weighted by return/advantage |

For CartPole:

\[ s_t=[x_t,\dot{x}_t,\theta_t,\dot{\theta}_t] \]

The policy predicts:

\[ \pi_\theta(a_t\mid s_t) \]

For its two actions:

\[ \pi_\theta(a_t\mid s_t)= \begin{bmatrix} P(a_t=0\mid s_t)\\ P(a_t=1\mid s_t) \end{bmatrix} \]

The neural network is still a classifier-like network. The difference is how we obtain the target action and how we calculate the loss.

**3.1 The important difference: where do the labels come from?**

In supervised classification:

```
Input image → Model → Prediction
                     ↓
              Compare with true label
```

The correct label comes from the dataset.

In Policy Gradient:

```
State → Policy → Action probability distribution
                    ↓
              Sample an action
                    ↓
             Environment executes it
                    ↓
              Receive reward
                    ↓
             Calculate advantage
```

**There is no externally provided correct action.**

Instead, the agent samples an action from its own policy:

\[ \boxed{ a_t\sim\pi_\theta(\cdot\mid s_t) } \]

The environment tells us **how successful the resulting behavior was through rewards.**

This is why Policy Gradient is not ordinary supervised learning.

However, we can borrow the mathematical machinery of maximum likelihood.


#### 4. From maximum likelihood to reward-weighted maximum likelihood

Recall the classification objective:

\[ J_{ML}(\theta)= \frac{1}{N}\sum_{i=1}^{N} \log P(y_i\mid x_i;\theta) \]

What if we replace:

- Input \(x_i\) with state \(s_t\).
- Label \(y_i\) with sampled action \(a_t\).

We obtain:

\[ J(\theta)= \frac{1}{N}\sum_{i=1}^{N} \log\pi_\theta(a_i\mid s_i) \]

This is maximum likelihood for the sampled state-action pairs.

But this is not yet Policy Gradient.

Why?

Because it treats every sampled action equally, regardless of whether the action led to good or bad outcomes.

We need to introduce the return or advantage.

----

**Policy Gradient with Automatic Differentiation**

Calculating the gradient explicitly:

\[ \nabla_\theta\log\pi_\theta(a_t|s_t) \]

for every sampled action is inconvenient.

Recall maximum likelihood:

\[ J_{ML}(\theta) = \frac{1}{N} \sum_i\sum_t \log\pi_\theta(a_t^{(i)}|s_t^{(i)}) \]

Policy Gradient simply weights each log probability by its return:

\[ \tilde J(\theta) = \frac{1}{N} \sum_i\sum_t \log\pi_\theta(a_t^{(i)}|s_t^{(i)}) \hat Q_t^{(i)} \]

This is essentially **reward-weighted maximum likelihood**.


So we construct a **pseudo-loss loss function as weighted maximum likelyhood** whose gradient is the desired policy gradient.

\[ \boxed{ \tilde J(\theta) = \frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{H} \log\pi_\theta(a_t^{(i)}|s_t^{(i)}) \hat Q_t^{(i)} } \]

Then automatic differentiation calculates:

\[ \nabla_\theta\tilde J(\theta) \]

which gives the desired gradient estimator.

Note: This is a pseudo-objective for gradient computation, not necessarily the original RL objective.




**4.1 Weight each action by its return**

Suppose we collect some trajectories.

Imagine two sampled actions:

| Action    | Result                              | Return |
| --------- | ----------------------------------- | ------ |
| \(a_1\) | Contributed to a successful episode | +100   |
| \(a_2\) | Contributed to a poor episode       | +10    |

We want to reinforce the first action more strongly than the second.

So we weight each log-probability by its return:

\[ \boxed{ \tilde J(\theta)= \frac{1}{N}\sum_{i=1}^{N} \log\pi_\theta(a_i\mid s_i)Q_i } \]

Here, \(Q_i\) represents a return or estimated action value associated with the sampled action.

Taking the gradient:

\[ \nabla_\theta\tilde J(\theta) = \frac{1}{N}\sum_{i=1}^{N} \nabla_\theta\log\pi_\theta(a_i\mid s_i)Q_i \]

This is the **policy-gradient estimator**.

The important connection is:

\[ \boxed{ \text{Policy Gradient} = \text{Reward-weighted maximum likelihood gradient} } \]

More precisely, it is a Monte Carlo estimate of the policy gradient using sampled state-action pairs and return weights.

**4.2 Intution: Why does the weighting work?**

Consider the following cases.

**Case A: Positive advantage**

\[ \hat A_t>0 \]

We want to increase the probability of the sampled action.

Maximizing:

\[ \log\pi_\theta(a_t\mid s_t)\hat A_t \]

encourages the policy to assign a higher probability to that action.

**Case B: Negative advantage**

\[ \hat A_t<0 \]

We want to decrease the probability of the sampled action.

Maximizing the same expression encourages its log-probability to decrease.

**Case C: Zero advantage**

\[ \hat A_t=0 \]

The action contributes no policy-gradient update.

This is exactly what we want: reinforce actions that performed better than expected, discourage actions that performed worse than expected.

#### 5. Why do we need a pseudo-loss?

Now we reach the key implementation question.

Our mathematical objective is to maximize:

\[ \tilde J(\theta)= \frac{1}{N}\sum_{i=1}^{N} \log\pi_\theta(a_i\mid s_i)\hat A_i \]

But PyTorch optimizers such as Adam use gradient descent:

\[ \theta\leftarrow\theta-\alpha\nabla_\theta L(\theta) \]

They minimize a loss.

Therefore, define:

\[ \boxed{ L_{PG}(\theta)= -\frac{1}{N}\sum_{i=1}^{N} \log\pi_\theta(a_i\mid s_i)\hat A_i } \]

Then:

\[ \begin{aligned} \nabla_\theta L_{PG}(\theta) &= -\frac{1}{N}\sum_i \nabla_\theta\log\pi_\theta(a_i\mid s_i)\hat A_i \end{aligned} \]

Gradient descent gives:

\[ \begin{aligned} \theta_{\text{new}} &=\theta-\alpha\nabla_\theta L_{PG}\\ &=\theta+\frac{\alpha}{N} \sum_i\nabla_\theta\log\pi_\theta(a_i\mid s_i)\hat A_i \end{aligned} \]

This is gradient ascent on the policy-gradient objective.


We call this a *pseudo-loss* because it is a convenient scalar function whose gradient gives the desired policy-gradient estimator. It is not the original expected-return objective itself.

#### 6. Implement Policy Gradient in PyTorch

Now we can almost directly translate the mathematical equations into code.

Let's use CartPole, where:

- State dimension: 4.
- Number of actions: 2.
- Policy output: 2 logits.
- Action distribution: Categorical.

**6.1 Step 1 — Define the policy network**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim=4, action_dim=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim)
        )

    def forward(self, obs):
        logits = self.network(obs)
        return logits
```

Notice that we return logits, not probabilities.

Why?

Because PyTorch's `Categorical` distribution can construct the probability distribution directly from logits:

You can use it in several ways:
```python
# Sample an action
action = dist.sample()

# Calculate probability of a particular action
prob = dist.probs[0]

# Calculate log probability of an action
log_prob = dist.log_prob(action)

# Calculate entropy of the distribution
entropy = dist.entropy()
```



**Supervised classification: cross_entropy()** : 
- does not sample an action.
- in Supervised classification, We already know the correct label:
- It evaluates how well the prediction matches a known label.
- The training objective is to increase the probability of the correct label.


For a classification problem, these two implementations produce the same loss:
```python
# Method 1: Cross entropy
loss1 = nn.functional.cross_entropy(logits, labels)

# Method 2: Categorical log probability
dist = Categorical(logits=logits)
loss2 = -dist.log_prob(labels).mean()
```

**Reinforcement learning: Categorical()**
- We do not know the correct action in advance. Instead, the policy samples an action, interacts with the environment, and receives a reward.


```python
logits = policy(obs)

dist = Categorical(logits=logits)

# Sample action from the policy
action = dist.sample()

# Calculate log probability of the sampled action
log_prob = dist.log_prob(action)

# Later, after collecting rewards and calculating advantages:

# Policy gradient loss
# Notice that we don't use cross_entropy() here. Instead, we calculate the log probability of each sampled action and weight it by its advantage.
loss = -(log_probs * advantages.detach()).mean()

optimizer.zero_grad()
loss.backward()
optimizer.step()

```

This is numerically stable and avoids manually implementing softmax.

In reinforcement learning, this is exactly what we want: a probability distribution over possible actions, given the current state.

The deeper connection is that policy gradient uses the same log-likelihood mathematics as maximum likelihood estimation, but replaces the supervised label with a sampled action and introduces the advantage as a weight.






**6.2 Step 2 — Sample actions during environment interaction**

During trajectory collection:

```
with torch.no_grad():
    logits = policy(obs)
    dist = Categorical(logits=logits)

    action = dist.sample()
```

Mathematically:

\[ a_t\sim\operatorname{Categorical} \left(\pi_\theta(\cdot\mid s_t)\right) \]

For example:

```
Policy output:
    logits = [0.2, 1.0]

Categorical probabilities:
    [0.31, 0.69]

Sampled action:
    1
```

We store the following information during rollout:

```python
states.append(obs)
actions.append(action)
rewards.append(reward)
```

We will use these samples to calculate the policy gradient later.

**6.3 Step 3 — Calculate returns or advantages**

Suppose we have already collected a batch of trajectories.

For the simplest REINFORCE implementation, calculate the reward-to-go:

\[ G_t=\sum_{t'=t}^{T}\gamma^{t'-t}r_{t'} \]

If we use a baseline:

\[ \hat A_t=G_t-b(s_t) \]

For now, assume the advantages have already been calculated and stored in a tensor.

```python
states = torch.tensor(states, dtype=torch.float32)
actions = torch.tensor(actions, dtype=torch.long)
advantages = torch.tensor(advantages, dtype=torch.float32)
```

Suppose the shapes are:

```
states:      [1000, 4]
actions:     [1000]
advantages:  [1000]
```

Here, 1,000 represents the total number of sampled transitions across all trajectories.

**6.4 Step 4 — Calculate log probabilities**

This is the most important line:

```python
logits = policy(states)
dist = Categorical(logits=logits)
log_probs = dist.log_prob(actions)
```

Let's connect this to the mathematics:

```
log_probs = dist.log_prob(actions)
```

computes:

\[ \boxed{ \log\pi_\theta(a_t\mid s_t) } \]

For all 1,000 sampled transitions, the output shape is:

```
log_probs: [1000]
```

Notice that we are not calculating the log probability of every possible action.

We calculate the log probability of the **action that was actually sampled**.

This is exactly what REINFORCE requires.

**6.5 Step 5 — Construct the pseudo-loss**

The mathematical equation is:

\[ L_{PG}(\theta)= -\frac{1}{N}\sum_{i=1}^{N} \log\pi_\theta(a_i\mid s_i)\hat A_i \]

Its PyTorch implementation is:

```
loss = -(log_probs * advantages.detach()).mean()
```

Let's break it down:

| Code                     | Mathematical meaning                   |
| ------------------------ | -------------------------------------- |
| `log_probs`              | \(\log\pi_\theta(a_i\mid s_i)\)     |
| `advantages`             | \(\hat A_i\)                         |
| `log_probs * advantages` | Weighted log-likelihood                |
| Negative sign            | Convert maximization into minimization |
| `.mean()`                | Average across sampled transitions     |

**Why&#x20;**`advantages.detach()`**?**

This is an important detail.

The advantage is a weighting factor for the policy-gradient update. We do not want the policy optimizer to change the advantage itself to artificially reduce the loss.

Therefore:

```
advantages.detach()
```

tells PyTorch not to propagate gradients through the advantage calculation.

In mathematical notation, during this policy update, we treat:

\[ \hat A_i=\operatorname{stopgrad}(\hat A_i) \]

If the advantages are already computed from NumPy arrays or otherwise have no computation graph, `.detach()` is not strictly necessary, but it is a useful explicit convention.

**6.6 Step 6 — Backpropagation and parameter update**

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

This is identical to ordinary supervised learning.

But the loss is different.

The complete policy update looks like this:

```python
def update_policy(policy, optimizer, states, actions, advantages):

    # Forward pass
    logits = policy(states)

    # Construct categorical action distribution
    dist = Categorical(logits=logits)

    # Log probability of each sampled action
    log_probs = dist.log_prob(actions)

    # Reward-weighted maximum likelihood pseudo-loss
    loss = -(log_probs * advantages.detach()).mean()

    # Backpropagation
    optimizer.zero_grad()
    loss.backward()

    # Update policy parameters
    optimizer.step()

    return loss.item()
```

Core Policy Gradient implementation

This is the central idea you need to understand for the homework.

#### 7. Connect PyTorch implementation to the original classification loss

There is an especially useful observation here.

In classification, we used:

```
loss = F.cross_entropy(logits, labels)
```

Recall that cross-entropy with integer class labels is equivalent to:

\[ L_{CE}=-\frac{1}{N}\sum_i\log\pi_\theta(y_i\mid x_i) \]

For Policy Gradient, we use:

\[ L_{PG}=-\frac{1}{N}\sum_i \hat A_i\log\pi_\theta(a_i\mid s_i) \]






Important implementation detail:

The code uses negative log likelihood because standard optimization minimizes loss.

Mathematically:

\[ L(\theta) = -\frac{1}{NT} \sum_{i,t} \log\pi_\theta(a_t^{(i)}|s_t^{(i)}) \hat Q_t^{(i)} \]

Minimizing \(L\) is equivalent to maximizing the pseudo-objective.

There is a subtlety here: the advantage/return weights should be treated as fixed targets during the policy update (stop-gradient), rather than allowing gradients to flow through them.



**Policy gradient:**

```python
# Given:
# actions - (N*T) x Da tensor of actions
# states - (N*T) x Ds tensor of states
# q_values – (N*T) x 1 tensor of estimated state-action values (with baseline subtracted)

# Build the graph:
logits = policy(states) # This should return (N*T) x Da tensor of action 
#  the policy is stochastic ,This is the policy's probability distribution.
dist = Categorical(logits=logits)  
# Sample an action following the policy's probability distribution.
# The sampling process is stochastic.
actions = dist.sample()

# Both implementations are mathematically equivalent:
# method-1
# Why `reduction="none"`? 
# The default `reduction="mean"` would average the losses too early.
# Because we need an individual loss for every sampled action before multiplying it by its advantage. 
negative_log_likelihood = F.cross_entropy(    logits,    actions,    reduction="none")
loss = (negative_log_likelihood * advantages.detach()).mean()


# Method-2:
# How likely was the action we just selected, according to our current policy? Express that likelihood in logarithmic form.
log_prob = dist.log_prob(actions)
loss = -(log_prob* advantages.detach()).mean()


# Backpropagation
optimizer.zero_grad()
loss.backward()
optimizer.step()

```


| Operation    | Mathematical meaning             | Purpose                                   |
| ------------ | -------------------------------- | ----------------------------------------- |
| `sample()`   | \(a\sim\pi_\theta(\cdot\|s)\) | Select an action                          |
| `log_prob()` | \(\log\pi_\theta(a\|s)\)      | Evaluate the selected action's likelihood |

Also, `sample()` is not differentiable through the sampled action itself. However, `log_prob()` is differentiable with respect to the policy parameters.




#### 8. A subtle but important distinction: why this is not ordinary supervised learning

Let's compare the two training processes.

**Supervised classification**
- Input \(x\) + Ground-truth label \(y\)
- Calculate \(-\log P(y\mid x)\)
- Minimize classification loss

**Policy Gradient**
- State \(s\) → Sample action \(a\) → Environment → Reward
- Calculate \(-\hat A\log P(a\mid s)\)
- Minimize policy-gradient pseudo-loss

There are three major differences:

1. **The labels are generated by the policy itself.** There is no external ground-truth action.
2. **The loss is weighted by the outcome.** The advantage determines whether an action should become more or less likely.
3. **The training data distribution depends on the policy.** Updating the policy changes which states and actions will be sampled in future rollouts.

The third point is particularly important.

In supervised learning, the dataset is usually treated as **fixed**.

In **on-policy** reinforcement learning, changing the policy changes the distribution of future trajectories:

\[ \tau\sim p_\theta(\tau) \]

This is one reason Policy Gradient training can be noisier and more sensitive to hyperparameters.

**On-policy learning**

In vanilla Policy Gradient / REINFORCE:
\[
\tau_i \sim p_{\theta_k}(\tau)
\]

You collect trajectories using the current policy \(\pi_{\theta_k}\), then calculate the gradient:
\[
\hat g_k =\
\frac{1}{N}\sum_{i=1}^{N}
\sum_{t=0}^{T_i-1}
\nabla_\theta \log\pi_{\theta_k}(a_t^i|s_t^i)
\hat A_t^i
\]

Then update:
\[
\theta_{k+1}=\theta_k+\alpha\hat g_k
\]

The next iteration collects fresh trajectories using \(\pi_{\theta_{k+1}}\).

This is why training data changes from iteration to iteration.

It also explains why vanilla policy gradient generally cannot simply reuse old trajectories indefinitely: those trajectories were generated by an older policy, and their action probabilities no longer correspond to the current policy.


#### 9. One mathematical detail to remember

The lecture writes:

\[ \tilde J(\theta)= \frac{1}{N}\sum_i\sum_t \log\pi_\theta(a_t^{(i)}\mid s_t^{(i)}) \hat Q_t^{(i)} \]

In the PyTorch implementation, we often flatten all transitions and take a mean:

```
loss = -(log_probs * advantages).mean()
```

These expressions can differ by a constant scaling factor depending on whether the normalization is by:

- Number of trajectories.
- Total number of transitions.
- Number of trajectories and time steps.

A constant positive scaling does not change the theoretical gradient direction, but it does change its magnitude. Consequently, it can affect the effective learning rate and training behavior.

Also, the actions in the batch were sampled using the policy before the update. During optimization, we recompute their log probabilities using the current policy parameters. This is essential for obtaining the gradient.

#### 10. Knowledge check: test your understanding

Try reasoning through these three questions.

**Question 1 — Classification connection**

Why is this:

```
loss = F.cross_entropy(logits, actions)
```

not sufficient for Policy Gradient?

**Question 2 — Advantage weighting**

Suppose:

```
log_prob = -0.5advantage = 10.0
```

What is the weighted pseudo-loss?

What happens to the selected action's probability after a gradient-descent update?

**Question 3 — Negative advantage**

Suppose:

```
log_prob = -0.5advantage = -10.0
```

What is the weighted pseudo-loss now?

Does gradient descent increase or decrease the probability of the sampled action?

These questions test whether you understand the relationship between maximum likelihood, the sign of the advantage, and gradient descent—not just the PyTorch syntax.

**My suggested next step:** Implement the `Categorical`-based policy loss yourself in your CS285 `PGAgent` and compare its gradients with the cross-entropy implementation. They should agree, up to numerical precision, when given identical logits, actions, and advantages.







### Practical considerations

The final slide highlights several practical observations:

| Issue                     | Recommendation                                                     |
| ------------------------- | ------------------------------------------------------------------ |
| High gradient variance    | Use much larger batches                                            |
| Noisy gradients           | Expect more instability than supervised learning                   |
| Learning-rate sensitivity | Tune carefully                                                     |
| Adaptive learning rates   | Adam can be a reasonable option                                    |
| Training stability        | Consider policy-gradient-specific learning-rate adjustment methods |

The main message is:

Policy Gradient is not supervised learning. Its gradient estimates are inherently noisy because they depend on sampled trajectories and stochastic rewards.

## 6. Overall Algorithm — Putting Everything Together

The following diagram summarizes the evolution from basic REINFORCE to the variance-reduced implementation.

### Policy Gradient Training Pipeline

1. Policy Network : \(\pi_\theta(a_t|s_t)\)

2. Collect Trajectories : Sample actions and rewards from environment

3. Calculate Reward-to-Go : \(\hat Q_t=\sum_{t'=t}^{H}r_{t'}\)

4. Subtract Baseline : \(\hat A_t=\hat Q_t-b_t\)

5. Construct Pseudo-Loss : \(-\log\pi_\theta(a_t|s_t)\hat A_t\)

6. Backpropagation and Update : \(\theta\leftarrow\theta+\alpha\nabla_\theta J(\theta)\)

Repeat until convergence

### Key Equations Cheat Sheet

These are the equations worth remembering from this lecture.

| Concept              | Equation                                                                               |
| -------------------- | -------------------------------------------------------------------------------------- |
| RL objective         | \(J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)]\)                               |
| Log-derivative trick | \(\nabla_\theta p=p\nabla_\theta\log p\)                                           |
| Trajectory gradient  | \(\nabla_\theta\log p_\theta(\tau)=\sum_t\nabla_\theta\log\pi_\theta(a_t\|s_t)\) |
| REINFORCE            | \(\nabla_\theta J=\mathbb E[\sum_t\nabla_\theta\log\pi_\theta(a_t\|s_t)R(\tau)]\) |
| Baseline             | \(\mathbb E[\nabla_\theta\log\pi_\theta(a\|s)b(s)]=0\)                             |
| Reward-to-go         | \(\hat Q_t=\sum_{t'=t}^{H}r_{t'}\)                                                 |
| Advantage estimate   | \(\hat A_t=\hat Q_t-b_t\)                                                            |
| Policy update        | \(\theta\leftarrow\theta+\alpha\nabla_\theta J(\theta)\)                            |

###  Connections to Other RL Algorithms

This lecture establishes the foundation for several important algorithms.

| Algorithm    | Relationship to this lecture  | Main additional idea                            |
| ------------ | ----------------------------- | ----------------------------------------------- |
| REINFORCE    | Basic algorithm               | Monte Carlo policy gradient                     |
| Actor-Critic | Builds on Policy Gradient     | Learn a critic to estimate value/advantage      |
| A2C / A3C    | Actor-Critic variants         | Advantage estimation and parallel sampling      |
| PPO          | Modern policy-gradient method | Clipped surrogate objective                     |
| TRPO         | Policy optimization           | Trust-region constraints                        |
| GAE          | Variance reduction            | Bias-variance trade-off in advantage estimation |

One particularly important connection:

\[ \boxed{ A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s) } \]

This is the advantage function.

It measures how much better an action is compared with the average expected outcome from the same state.

The baseline in REINFORCE naturally leads to this idea. In Actor-Critic methods, the value network estimates \(V^\pi(s)\), while the policy network uses the resulting advantage to update its action probabilities.

This is the conceptual bridge from REINFORCE to Actor-Critic and PPO.

### Knowledge Check

I recommend understanding these five questions before moving to Actor-Critic.

Policy Gradient Quiz

0/5 answered

1. Why do we use the log-derivative trick instead of directly differentiating the trajectory probability?

It eliminates the need for sampling

It converts the gradient of a probability distribution into a log-probability gradient that can be estimated using samples

It makes the environment differentiable

2. Why does the environment transition probability disappear from the policy gradient derivation?

The transition probability is always 1

The transition dynamics do not depend on policy parameters θ

The environment is deterministic

3. Why can we subtract a baseline without introducing bias?

Because the baseline is always zero

Because the expected score function E[∇log π] equals zero

Because rewards are normalized

4. Why is reward-to-go better than the full trajectory return?

It increases the total reward

It removes rewards from the past that the current action could not have influenced

It eliminates all stochasticity

5. What is the main difference between MLE and Policy Gradient?

Policy Gradient uses a reward/advantage multiplier to weight action log probabilities

MLE requires a neural network

Policy Gradient does not use gradient descent or ascent

Submit answers

My recommendation for your next learning step: Focus on understanding why REINFORCE has high variance and how the baseline leads to the advantage function. These two ideas are essential for understanding Actor-Critic, GAE, and PPO.

The most important conceptual takeaway from this lecture is:

Policy Gradient transforms reinforcement learning into reward-weighted optimization of action probabilities. Baselines and causality make this optimization more statistically efficient.

lec-5[1].pdf