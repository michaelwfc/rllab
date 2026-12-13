# Homework 2: Policy Gradients

## Setup

For general setup and Modal instructions, see Homework 1's README.





## Examples

Here are some example commands. Run them in the `hw2` directory.

* To run on a local machine:
  ```bash
  uv run src/scripts/run.py --env_name CartPole-v0 -n 100 -b 1000 --exp_name cartpole
  ```


* To run on Modal:
  ```bash
  uv run modal run src/scripts/modal_run.py --env_name CartPole-v0 -n 100 -b 1000 --exp_name cartpole
  ```
  * Note that Modal is likely not necessary for this assignment.
In testing, training was much faster on a local laptop CPU than on Modal.
However, you may still use Modal if you wish.
  * You may request a different GPU type, CPU count, and memory size by changing variables in `src/scripts/modal_run.py`
  * Use `modal run --detach` to keep your job running in the background.

## Troubleshooting

* If you see an error about `swig` when installing `box2d-py`, you may need to install `swig` and `cmake` on your machine.
If you are using a Mac and have Homebrew installed, you can run `brew install swig cmake`.
On Modal, it should already be installed.


# Solution

## 3 Vanilla Policy Gradients



### 3.2 Experiments

**Answer the following questions briefly:**

– Which value estimator has better performance without advantage normalization: the trajectorycentric one, or the one using reward-to-go?
A: the eval average return seem a bit same, but the std return for  the one using reward-to-go is obviouse smaller than the trajectorycentric with gamma, which means  the one using reward-to-go is better

– Between the two value estimators, why do you think one is generally preferred over the other?
A: reward-to-go, because it ignore the reward before the time step and recude the variance

– Did advantage normalization help?
A: yeah , it help, the std return is quite smaller and average return are after the first 30-50 steps  more stable than the above 2 methods

– Did the batch size make an impact?
A: yeach, when the batch size is 1000,  the trajectorycentric one, or the one using reward-to-go did not convert to 200 of eval average return ,
but  when the batch size is 4000, all the experiment convert to 200 of eval average return


## 4 Using a Neural Network Baseline
For CS285 HW2 Section 4, the algorithm is still presented as Policy Gradient with a learned neural network baseline. It has two neural networks—the policy network and the value network—but its policy-gradient estimator still uses Monte Carlo reward-to-go.

The key distinction is not whether a value network exists. It is how the value network is used to construct the policy update, and how the actor and critic interact during learning.

----

### **CartPole-v0 vs. HalfCheetah-v4**

These are two very different reinforcement learning environments used to study policy gradient algorithms.

- **CartPole-v0** is a simple, discrete-action control problem. It is useful for understanding REINFORCE, policy gradients, and basic neural-network training.
- **HalfCheetah-v4** is a continuous-control locomotion problem. It is useful for studying Gaussian policies, value-function baselines, GAE, and more advanced policy optimization algorithms.

The key difference is that CartPole asks the agent to **keep a system balanced**, while HalfCheetah asks the agent to **learn coordinated locomotion to move forward quickly**.

#### **1. CartPole-v0**

[Cart Pole - Gym Documentation](https://images.openai.com/static-rsc-4/TW4VCcGWoJRfuytcNrTPErGUdA31WSj9l5gAwXguTJRqEGxyv17wFv00D63PV3KbLekMpAU0ATxTgA8OjPUjKCRGYntLj1637BxIcclFNKg3phlFuDGBfmBOvY7N6wx8EBzsy-Mc6wmAVGksxYJSibAn3xbL6MCWRx_sy3coDc4?purpose=inline)

[mgoulao.github.io](https://mgoulao.github.io/gym-docs/environments/classic_control/cart_pole/?utm_source=chatgpt.com)

**1.1 What is the task?**

CartPole consists of a cart moving along a horizontal track, with a pole attached to the cart by a joint.

The pole is free to rotate around the joint. The agent controls the cart by applying a horizontal force.

The objective is:

**Keep the pole upright for as long as possible without allowing the cart to move outside the track boundaries.**

This is a classic control-theory problem: an inverted pendulum.

**1.2 Observation space**

The environment provides four state variables:

\[ s_t = \begin{bmatrix} x_t\ \dot{x}_t\ \theta_t\ \dot{\theta}_t \end{bmatrix} \]

| Variable              | Meaning               |
| --------------------- | --------------------- |
| \(x_t\)             | Cart position         |
| \(\dot{x}_t\)      | Cart velocity         |
| \(\theta_t\)        | Pole angle            |
| \(\dot{\theta}_t\) | Pole angular velocity |

The observation is a 4-dimensional continuous vector.

The agent does not directly control the pole. It controls the cart, and the pole responds according to the system's physics.

**1.3 Action space**

CartPole-v0 has a discrete action space:

\[ \mathcal A=\{0,1\} \]

| Action | Meaning                |
| ------ | ---------------------- |
| 0      | Push cart to the left  |
| 1      | Push cart to the right |

The policy network produces two logits:

```
logits = policy(obs)# Shape: [batch_size, 2]dist = torch.distributions.Categorical(logits=logits)action = dist.sample()
```

The categorical distribution determines the probability of choosing each action.

For example:

\[ \pi_\theta(a|s)= \begin{cases} 0.3 & a=0 \\ 0.7 & a=1 \end{cases} \]

The agent chooses the rightward action with probability 0.7.

**1.4 Reward function**

The original CartPole reward is:

\[ r_t=+1 \]

for each time step the pole remains within the allowed conditions.

The episode ends when the pole falls too far or the cart moves outside the permitted track range, or when the time limit is reached.

Therefore, the undiscounted episode return is essentially the number of steps survived:

\[ R(\tau)=\sum_{t=0}^{T-1}r_t=T \]

This makes the environment particularly easy to understand: a higher return means better balancing performance.

**1.5 Episode termination**

For CartPole-v0:

- Maximum episode length: 200 steps.
- The pole falling beyond the allowed angle terminates the episode.
- The cart exceeding the position limit terminates the episode.
- Reaching the time limit truncates the episode.

A perfect episode can obtain a return of 200.

Useful for learning

CartPole is a good starting point because it has:

- A small observation space: 4 dimensions.
- Only two discrete actions.
- A simple reward function.
- Relatively inexpensive environment interactions.

#### **2. HalfCheetah-v4**

[A simple introduction to Meta-Reinforcement Learning | InstaDeep - Decision-Making AI For The Enterprise](https://images.openai.com/static-rsc-4/6qbf24ad_MjyriAC1OF7hUgIpnEucFra5b0m8VAJZQlNrz8grg5JhiPoF2YAmvHBTsiaz8i_YY87UyWTtqmgihDFO4TZMyfdQP3YiGMlXmeQBa_mg5xn2UhgUUaPjFRawCVKqhzMqLSbvFuq-bxO6LTYxmaqHUPvcqUPofomerQ?purpose=inline)

[instadeep.com](https://instadeep.com/2021/10/a-simple-introduction-to-meta-reinforcement-learning/?utm_source=chatgpt.com)

**2.1 What is the task?**

HalfCheetah is a simulated two-dimensional robotic cheetah-like body.

It has a torso and articulated legs, with multiple joints controlled by motors.

The agent controls the torque applied to the joints to make the robot run forward.

The objective is:

**Learn a locomotion strategy that maximizes forward movement while avoiding excessive energy consumption and undesirable movements.**

Unlike CartPole, there is no single obvious action that keeps the system stable. The agent must learn coordinated movement involving multiple joints.

**2.2 Observation space**

HalfCheetah provides a much larger observation vector.

In the standard Gymnasium MuJoCo implementation:

\[ \boxed{\text{Observation dimension}=17} \]

The observation contains information about:

- Root position and orientation-related quantities (with some global coordinates excluded).
- Joint positions.
- Root linear and angular velocities.
- Joint velocities.

The exact observation layout is defined by the environment implementation.

Conceptually:

\[ s_t= \begin{bmatrix} \text{body configuration}\\ \text{joint positions}\\ \text{body velocities}\\ \text{joint velocities} \end{bmatrix} \]

The agent needs to understand the robot's current configuration and movement to choose appropriate motor commands.

**2.3 Action space**

HalfCheetah has a continuous action space:

\[ \mathcal A\subseteq\mathbb R^6 \]

There are six actuated joints.

Each action dimension represents a motor control command, generally normalized to:

\[ a_t^{(i)}\in[-1,1] \]

Unlike CartPole, the agent does not choose between two discrete actions. It must produce six continuous values.

For example:

\[ a_t= \begin{bmatrix} 0.2\\ -0.5\\ 0.8\\ 0.1\\ -0.3\\ 0.6 \end{bmatrix} \]

These values represent the control commands for the six actuators.

**2.4 How does the policy network work?**

This is where HalfCheetah becomes particularly relevant to your CS285 Policy Gradient homework.

For continuous actions, a common policy is a Gaussian distribution:

\[ \pi_\theta(a|s)= \mathcal N\left( \mu_\theta(s), \operatorname{diag}(\sigma_\theta^2) \right) \]

The policy network predicts the mean action:

\[ \mu_\theta(s)\in\mathbb R^6 \]

The standard deviation may be represented by learned parameters or fixed parameters, depending on the implementation.

For example:

```
mean = policy(obs)  # [batch_size, 6]

std = torch.exp(log_std)

dist = torch.distributions.Normal(mean, std)

action = dist.sample()
```

In practice, a diagonal multivariate Gaussian can be constructed using `Independent(Normal(...), 1)` when you want the joint action log probability to have shape `[batch_size]`.

The important difference:

| CartPole                  | HalfCheetah                                |
| ------------------------- | ------------------------------------------ |
| Categorical distribution  | Gaussian distribution                      |
| Discrete actions          | Continuous actions                         |
| Select one of two actions | Generate six continuous values             |
| Two policy logits         | Six action means, plus variance parameters |

**2.5 Reward function**

HalfCheetah uses a more sophisticated reward function.

Conceptually:

\[ r_t = r_{\text{forward}} - r_{\text{control}} \]


The forward reward encourages the robot to move forward, while the control cost penalizes excessive actuator usage.


More specifically, the standard reward combines:

**Forward velocity reward**

\[ r_{\text{forward}} = w_v \cdot v_x \]

where \(v_x\) is the forward velocity.

**Control cost**

\[ r_{\text{control}} = w_c \sum_i a_i^2 \]

where \(a_i\) is the action applied to actuator \(i\).

The environment's actual implementation uses specific coefficients and computes forward velocity from the change in the torso's horizontal position over the simulation interval.

The goal is not simply to move forward as quickly as possible: excessive control effort is penalized.




**2.6 Episode termination**

HalfCheetah-v4 has a default time limit of 1,000 environment steps.

Unlike CartPole, the standard HalfCheetah-v4 environment does not normally terminate simply because the robot falls over. It is designed as a continuous locomotion benchmark.

The maximum episode length is therefore generally determined by the time limit.

#### **3. Side-by-side comparison**

| Property               | CartPole-v0                  | HalfCheetah-v4                                |
| ---------------------- | ---------------------------- | --------------------------------------------- |
| Environment type       | Classic control              | MuJoCo physics simulation                     |
| Task                   | Balance an inverted pendulum | Learn to run forward                          |
| Observation dimension  | 4                            | 17                                            |
| Action dimension       | 2 discrete choices           | 6 continuous values                           |
| Action space           | `Discrete(2)`                | `Box(-1, 1, (6,))`                            |
| Policy distribution    | Categorical                  | Gaussian                                      |
| Reward                 | +1 per timestep              | Forward velocity − control cost               |
| Maximum episode length | 200                          | 1,000                                         |
| Early termination      | Yes, when balancing fails    | Normally no                                   |
| Main challenge         | Stability and balance        | Coordinated locomotion and continuous control |

Sources: [CartPole documentation](https://gymnasium.farama.org/v0.26.3/environments/classic_control/cart_pole/?utm_source=chatgpt.com) and [HalfCheetah-v4 documentation](https://gymnasium.farama.org/v0.26.3/environments/mujoco/half_cheetah/?utm_source=chatgpt.com).&#x20;




#### **4. Why CS285 uses both environments**

This is particularly important for understanding the progression of your Policy Gradient homework.

**CartPole: learn the fundamentals**

You can focus on the policy gradient algorithm without worrying about complicated action representations.

The workflow is:

**State** \(s_t\in\mathbb R^4\)

**Policy network** → 2 logits

**Categorical distribution** → discrete action

**Environment** → reward and next state

**REINFORCE / Policy Gradient update**

You learn:

- How to collect trajectories.
- How to calculate discounted returns and reward-to-go.
- How to calculate log probabilities.
- How to implement the policy gradient loss.
- How to evaluate a learned policy.

**HalfCheetah: learn more challenging policy optimization**

HalfCheetah introduces two major challenges:

1. **Continuous action distributions:** You need to model a Gaussian policy instead of a categorical policy.
2. **More complex dynamics:** The agent must learn coordinated control of six actuators.

The workflow becomes:

- **State** \(s_t\in\mathbb R^{17}\)
- **Policy network** → Gaussian parameters
- **Gaussian distribution** → 6-dimensional action
- **MuJoCo simulation** → reward and next state
- **Policy Gradient + Value Baseline**

This is where the value-function baseline becomes especially useful.

For HalfCheetah, the returns can have substantial variation because the robot's movement and reward depend on many interacting physical variables.

A learned baseline helps reduce the variance of policy gradient estimates:

\[ \hat A_t=G_t-V_\phi(s_t) \]

You will also encounter GAE (Generalized Advantage Estimation), which uses the value network to construct advantage estimates using TD residuals.

#### **5. A few implementation details worth remembering**

**First: action clipping in HalfCheetah.**

A Gaussian distribution has unbounded support, whereas the environment expects actions within \([-1,1]\).

A sampled Gaussian action can exceed these bounds. Check how your CS285 implementation handles this, typically by clipping actions before sending them to the environment. Note that clipping the sampled action and calculating its log probability as if it were an unclipped Gaussian sample is an approximation, not an exact transformed Gaussian policy.

**Second: observation dimensions are not the same as action dimensions.**

For HalfCheetah:

```
obs.shape    # (17,)
action.shape # (6,)
```

The policy maps 17 input features to six action means. It does not map 17 features to 17 actions.

**Third: distinguish termination from truncation.**

In Gymnasium's newer API:

```
next_obs, reward, terminated, truncated, info = env.step(action)
```

- `terminated`: the task's own terminal condition occurred.
- `truncated`: the episode ended because of an external limit, usually the time limit.

This distinction matters when implementing TD targets and GAE because a time-limit truncation may still require bootstrapping from the final state.

#### **6. Important version note**

The environment IDs identify particular configurations, not just different names.

- `CartPole-v0` has a 200-step limit; `CartPole-v1` has a 500-step limit.
- `HalfCheetah-v4` is retained for reproducibility. Gymnasium subsequently introduced `HalfCheetah-v5`, with changes to the environment configuration, including the control-cost behavior.

For your CS285 homework, use the environment versions specified by the assignment rather than silently substituting newer versions.&#x20;




**My recommendation for your study:** Master CartPole first, especially the complete REINFORCE implementation. Then move to HalfCheetah and pay particular attention to Gaussian policies, value-function regression, and GAE. Those concepts form a much more useful foundation for modern continuous-control algorithms such as PPO and SAC.


----

### Neural Network Baseline vs Actor-Critic algorithm

**Your question identifies an important distinction in reinforcement learning: using a value function as a baseline does not automatically make an algorithm an Actor-Critic algorithm.**


For CS285 HW2 Section 4, the algorithm is still presented as **Policy Gradient with a learned neural network baseline**. It has two neural networks—the policy network and the value network—but its policy-gradient estimator still uses Monte Carlo reward-to-go.

The key distinction is not whether a value network exists. It is **how the value network is used to construct the policy update, and how the actor and critic interact during learning.**

Let's derive that distinction using the notation in your HW2 assignment.

#### 0. Why we train Policy Gradient with Baseline

##### Two different optimization problems:
There are two different optimization problems:
- **Policy optimization**: Find a policy that maximizes expected cumulative reward.
- **Gradient variance reduction**: Estimate the direction of policy improvement more reliably.
The value baseline primarily helps with the second problem, which can indirectly improve the first.



It does not directly optimize for consistent episode returns.

This distinction becomes especially important when you move from REINFORCE to Actor-Critic, GAE, and PPO.


#### **1. What exactly does HW2 Section 4 implement?**

On page 7, Section 4.1 says:

- The value-function neural network is trained in `PGAgent.update()` along with the policy-gradient update.
- Its predictions are subtracted from reward-to-go to estimate the advantage.
- The baseline network is trained for multiple gradient steps per policy update.

The assignment's estimator is:

\[ \hat A_t = G_t - V_\phi^\pi(s_t) \]

where:

\[ G_t = \sum_{t'=t}^{H-1} \gamma^{t'-t}r(s_{t'},a_{t'}) \]

Here:

- \(G_t\): Monte Carlo reward-to-go.
- \(V_\phi^\pi(s_t)\): learned approximation of the state value.
- \(\hat A_t\): estimated advantage.

The policy-gradient estimator becomes:

\[ \boxed{ \hat g_\theta = \frac{1}{N} \sum_{i=1}^{N} \sum_{t=0}^{H-1} \nabla_\theta\log\pi_\theta(a_t^i|s_t^i) \left[G_t^i-V_\phi^\pi(s_t^i)\right] } \]

This is still a Monte Carlo policy-gradient estimator with a learned baseline.

#### **2. How is the value network trained in HW2?**

The value network is trained as a regression model.

Its target is the sampled Monte Carlo reward-to-go:

\[ V_\phi^\pi(s_t)\approx G_t \]

The value-function loss is:

\[ \boxed{ L_V(\phi)= \frac{1}{B}\sum_{t=1}^{B} \left(V_\phi(s_t)-G_t\right)^2 } \]

where \(B\) is the number of sampled state-action transitions.

The training process has two separate optimization objectives:

**Actor (policy network):**

\[ L_{\text{actor}}(\theta)= -\frac{1}{B}\sum_{t=1}^{B} \log\pi_\theta(a_t|s_t) \underbrace{(G_t-V_\phi(s_t))}_{\hat A_t} \]

**Value network (baseline):**

\[ L_{\text{value}}(\phi)= \frac{1}{B}\sum_{t=1}^{B} (V_\phi(s_t)-G_t)^2 \]

Notice something important:

The value network does not directly determine the policy's action. Its purpose here is to estimate the expected return from a state, allowing us to subtract that expected return from the observed return.

In PyTorch, the implementation conceptually looks like this:

```python
# Critic / value network
values = baseline(obs).squeeze(-1)

# Monte Carlo reward-to-go
returns = torch.as_tensor(q_values, dtype=torch.float32)

# Train value network
baseline_loss = ((values - returns) ** 2).mean()

baseline_optimizer.zero_grad()
baseline_loss.backward()
baseline_optimizer.step()

# Estimate advantages
advantages = returns - baseline(obs).squeeze(-1)

# Train actor
log_probs = policy.get_log_prob(obs, actions)
actor_loss = -(log_probs * advantages.detach()).mean()

policy_optimizer.zero_grad()
actor_loss.backward()
policy_optimizer.step()
```

This is illustrative code; the exact implementation should follow the HW2 starter-code interfaces.

One implementation detail: detach the advantage before using it in the actor loss. Otherwise, the actor loss could propagate gradients into the value network, which is not the intended baseline optimization.

#### **3. What makes an algorithm Actor-Critic?**

The central idea of Actor-Critic is that two function approximators have complementary responsibilities:

**Actor — Policy network**

\[ \pi_\theta(a|s) \]

Selects actions and learns which actions to prefer.

Action interacts with environment

**Critic — Value network**

\[ V_\phi(s)\quad\text{or}\quad Q_\phi(s,a) \]

Evaluates states or state-action pairs and provides a learning signal to the actor.

Advantage / TD error

**Actor updates its policy using the critic's evaluation**

A common Actor-Critic implementation uses the temporal-difference (TD) error:

\[ \boxed{ \delta_t = r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t) } \]

This is a one-step estimate of the advantage:

\[ \hat A_t \approx \delta_t \]

The actor then uses:

\[ \boxed{ L_{\text{actor}} = -\mathbb E_t[ \log\pi_\theta(a_t|s_t)\operatorname{stopgrad}(\delta_t) ] } \]

The critic learns from the TD target:

\[ y_t=r_t+\gamma V_\phi(s_{t+1}) \]

\[ L_{\text{critic}} = \mathbb E_t[ (V_\phi(s_t)-y_t)^2 ] \]

For a true terminal transition, the bootstrap term is zero.

The important difference is that the critic uses its own predictions to estimate future returns, rather than waiting for the complete episode return.

#### **4. Policy Gradient with baseline vs Actor-Critic**

Let's compare them directly.

| Dimension                  | HW2: PG with neural baseline                                                                                 | Typical Actor-Critic                                                               |
| -------------------------- | ------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| Actor                      | Policy network                                                                                               | Policy network                                                                     |
| Critic                     | State-value network \(V_\phi(s)\)                                                                         | State-value or action-value network                                                |
| Advantage                  | \(G_t-V_\phi(s_t)\)                                                                                       | Often TD error or GAE                                                              |
| Return estimation          | Monte Carlo                                                                                                  | Often bootstrapped TD                                                              |
| Critic training target     | Complete sampled reward-to-go                                                                                | Often reward + predicted next-state value                                          |
| Requires complete episode? | Typically yes for its Monte Carlo target                                                                     | Not necessarily                                                                    |
| Bias and variance          | Monte Carlo estimate is unbiased for the return; learned baseline can introduce practical estimation effects | Bootstrapping introduces bias if the critic is inaccurate, often reducing variance |

The most important distinction is:

- **HW2 baseline:** Uses the observed complete future return \(G_t\) to estimate the advantage.
- **Typical Actor-Critic:** Uses the critic's prediction of future value to construct an advantage, often through TD learning.

#### **5. The connection: HW2 Section 4 → GAE → Actor-Critic**

This is where the concepts become particularly interesting.

Your HW2 assignment progressively introduces these methods:

**Step 1 — REINFORCE**

\[ \hat A_t=G_t \]

No baseline. Monte Carlo return directly weights the policy gradient.

**Step 2 — Policy Gradient with baseline (HW2 Section 4)**

\[ \hat A_t=G_t-V_\phi(s_t) \]

Reduces variance using a learned state-dependent baseline.

**Step 3 — One-step Actor-Critic**

\[ \hat A_t=\delta_t =r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t) \]

Uses bootstrapping to estimate the advantage.

**Step 4 — GAE (HW2 Section 5)**

\[ \hat A_t^{GAE} = \sum_{l=0}^{H-t-1}(\gamma\lambda)^l\delta_{t+l} \]

Combines multiple TD errors to control the bias-variance trade-off.

Notice that HW2 Section 5 explicitly uses the value network implemented in Section 4 to implement GAE. On page 8, the assignment calls this a simplified version of GAE-\(\lambda\).

In particular:

- When \(\lambda=0\), GAE reduces to the one-step TD error.
- When \(\lambda=1\), finite-horizon GAE recovers the Monte Carlo advantage estimate \(G_t-V_\phi(s_t)\), assuming the terminal handling and return conventions are consistent.

This is a useful conceptual bridge: the same value network can support both Monte Carlo baseline estimation and bootstrapped Actor-Critic-style learning.

#### **6. So, is HW2 Section 4 an Actor-Critic algorithm?**

There is a terminology nuance worth understanding.

**Under a broad architectural definition, yes:** it has an actor and a learned critic/value network, and both are trained during policy optimization.

**Under the narrower algorithmic distinction used in many RL courses, it is called Policy Gradient with a learned baseline, rather than a conventional bootstrapped Actor-Critic algorithm.**

The distinction is about the estimator, not simply the presence of two neural networks.

This is also why different textbooks and research papers sometimes use the term Actor-Critic somewhat differently.

#### **7. A knowledge-check question**

Consider the following two implementations:

**Algorithm A:**

\[ \hat A_t=G_t-V_\phi(s_t) \]

**Algorithm B:**

\[ \hat A_t=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t) \]

Both use the same policy network and the same value network.

Which statement is correct?

1. Both are REINFORCE because they use a policy network.
2. Algorithm A is Monte Carlo policy gradient with a learned baseline; Algorithm B is a one-step Actor-Critic-style estimator.
3. Algorithm A is Actor-Critic, but Algorithm B is not, because B uses TD learning.
4. They are mathematically equivalent regardless of the value-function accuracy.

Think about **why Algorithm B can update the policy before the episode finishes, while Algorithm A normally needs the future rewards from the episode**. That distinction is central to understanding Actor-Critic.


### How to train the critic (value network)

It means: **use the collected training data to train the critic (value network) multiple times, where the number of training iterations is controlled by&#x20;**`self.baseline_gradient_steps`**.**

Let's understand why this is done and what happens internally.

#### **1. What are we updating?**

In your Policy Gradient implementation, you have two neural networks:

| Network           | Purpose                                          | Training target             |
| ----------------- | ------------------------------------------------ | --------------------------- |
| Actor / Policy    | Learn which actions to take                      | Policy gradient             |
| Critic / Baseline | Estimate the expected future return from a state | Empirical returns \(G_t\) |

The critic approximates the state-value function:

\[ V_\phi(s_t)\approx \mathbb{E}[G_t\mid s_t] \]

You collected a batch of trajectories, so you have training data:

\[ \mathcal D=\{(s_t,a_t,G_t)\}_{t=1}^{N} \]

For critic training, we primarily need the pairs:

\[ \{(s_t,G_t)\}_{t=1}^{N} \]

The action \(a_t\) is not directly needed to train a state-value baseline.

#### **2. What does one critic update mean?**

First, define the critic's loss function:

\[ \boxed{ L_{\text{critic}}(\phi) = \frac{1}{N}\sum_{t=1}^{N} \left(V_\phi(s_t)-G_t\right)^2 } \]

This is simply Mean Squared Error (MSE).

The critic predicts a value for each state and compares it with the observed reward-to-go.

For example:

| State     | Actual return \(G_t\) | Predicted value \(V_\phi(s_t)\) | Error |
| --------- | ----------------------- | ---------------------------------- | ----- |
| \(s_1\) | 100                     | 80                                 | -20   |
| \(s_2\) | 80                      | 70                                 | -10   |
| \(s_3\) | 50                      | 60                                 | 10    |

The critic uses backpropagation and gradient descent to reduce these prediction errors.

One update means executing:

```
critic_optimizer.zero_grad()values = self.critic(obs).squeeze(-1)critic_loss = torch.nn.functional.mse_loss(values, returns)critic_loss.backward()critic_optimizer.step()
```

The key operation is:

```
critic_optimizer.step()
```

It updates the critic's parameters \(\phi\).

#### **3. What does&#x20;**`baseline_gradient_steps`**&#x20;mean?**

Suppose:

```
self.baseline_gradient_steps = 5
```

This means that, after collecting one batch of trajectories, you train the critic **five times using that same batch of data**.

**One batch of collected trajectories**

\((s_t, G_t)\), for all collected timesteps

**Critic training**

Step 1

Calculate MSE → Backpropagation → Update parameters

Step 2

Calculate MSE → Backpropagation → Update parameters

Step 3

Calculate MSE → Backpropagation → Update parameters

Step 4

Calculate MSE → Backpropagation → Update parameters

Step 5

Calculate MSE → Backpropagation → Update parameters

**Updated critic parameters&#x20;**\(\phi\)

Notice that the data remains the same, but the critic parameters change after every update.

Mathematically, each update performs:

\[ \phi_{k+1} = \phi_k-\alpha\nabla_\phi L_{\text{critic}}(\phi_k) \]

where:

- \(\phi_k\): critic parameters before update \(k\).
- \(\alpha\): learning rate.
- \(\nabla_\phi L\): gradient of the critic loss.

After five updates, you obtain \(\phi_5\).

#### **4. How to implement the TODO**

A typical implementation looks like this:

```
# Step 4: Train critic / baseline
if self.critic is not None:

    critic_losses = []

    for _ in range(self.baseline_gradient_steps):

        # Forward pass
        values = self.critic(obs).squeeze(-1)

        # MSE loss against empirical returns
        critic_loss = torch.nn.functional.mse_loss(
            values, returns
        )

        # Backpropagation and parameter update
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        critic_losses.append(critic_loss.item())

    critic_info = {
        "Baseline Loss": np.mean(critic_losses)
    }

    info.update(critic_info)
```

The exact optimizer attribute and logging key should follow your HW2 starter code.

#### **5. Why multiple updates on the same batch?**

This is an important design choice.

Imagine collecting 1,000 transitions from the environment.

You have already paid the computational cost of interacting with the environment to collect this data.

If you train the critic only once, it might not learn enough from those 1,000 samples.

Training it several times allows it to extract more information from the same collected batch.

However, there is a trade-off:

| Gradient steps | Potential effect                                                       |
| -------------- | ---------------------------------------------------------------------- |
| Too few        | Critic may underfit the collected data                                 |
| Moderate       | Better value estimates and potentially lower-variance policy gradients |
| Too many       | Overfitting to the collected batch; inaccurate estimates on new states |

This is particularly relevant in Policy Gradient because the critic's predictions are subsequently used to calculate advantages:

\[ \hat A_t=G_t-V_\phi(s_t) \]

A better critic can provide a more useful baseline, reducing the variance of the actor's gradient estimates.

**One subtle but important point:** In this HW2 implementation, the critic is trained using Monte Carlo returns \(G_t\), not TD targets. So these repeated updates are supervised regression updates on the collected trajectories, rather than repeated interactions with the environment.

#### **6. Check your understanding**

Suppose:

```
self.baseline_gradient_steps = 10
```

You collect 2,000 transitions in one iteration.

How many times does the critic optimizer update its parameters, assuming every gradient step completes successfully?

And does the actor collect 20,000 new transitions, or does the critic reuse the original 2,000 transitions?

This distinction is fundamental to understanding the separation between **environment sampling** and **gradient optimization** in policy gradient algorithms.



## 5. Implementing Generalized Advantage Estimation

### **1. Introduction to LunarLander-v2**

**LunarLander-v2** is a classic continuous-state reinforcement learning benchmark from OpenAI Gym. The task is to train an agent to control a lunar lander so that it safely descends and lands between two landing flags.

It is a useful environment for studying policy gradients, value functions, n-step returns, and Generalized Advantage Estimation (GAE), because the agent must make a sequence of decisions where both immediate control actions and long-term consequences matter.

[Exploring Reinforcement Learning: A Hands-on Example of Teaching OpenAI’s Lunar Lander to Land Using Actor-Critic Method with Proximal Policy Optimization (PPO) in PyTorch | by Hasan Hüseyin Uluay | Medium](https://images.openai.com/static-rsc-4/k0-6UPeCUGwkNvmzsVgPvWR_tHCcemn4icLZqKjshBGS087fwk6JoBCkLGl3bRWWE0UXB4cgO4a8QaiUnXi-nraCLGDFsbM3U-om1qg9oK7Jtl44f_EEZHd6mtYDnmccZdq2H2ddjNzHAuqPMe51B77fLIErT2KSms9ui4q9dS4?purpose=inline)

[PyTorch DQN Solves LunarLander-v2 - A Random Walk](https://images.openai.com/static-rsc-4/Gr3ED_cq2oNkR29w24t0LjTlgS5gt80_EDzXtoSzxEqwbdYQSS4z0RDmDylzgJ4Za8QBKfwTTIUNi9-dx7iAXrCH14TvKZhMVVctK03Dj6OFovzrD7VOro38dVztxDmgAuFxPZEx1jORvOcSG9WJj3IXn_BN1GsjbG65LD_2Drc?purpose=inline)

[Basic Usage - Gymnasium Documentation](https://images.openai.com/static-rsc-4/CzhUAk0a2PIy2d7kvxoaGujoyKYwEjxVvhlPzAnzbQjlHjKJjknz04j_EM-xmkahHywt3eRK-N13WY4aUyuRfIPduAstYXwoof2mc6-gfy5wPgynM-w8KZP-vi8wpH0pSbO4zNAIr1sW9EGBkE_zNJuJrSTJTvzBFQ-R8Hj7GhY?purpose=inline)



#### **1.1 What is the objective?**

Imagine a spacecraft approaching the lunar surface:

- It starts in the air with an initial position and velocity.
- It must control its descent using its main engine and side engines.
- It should reduce its velocity before reaching the ground.
- It should land safely between the two flags.
- Crashing, landing outside the target area, or using excessive fuel can lead to poor returns.

The agent does not receive an instruction such as "reduce horizontal velocity." It only receives observations and rewards, and must learn a control policy:

\[ \pi_\theta(a_t\mid s_t) \]

The objective is to maximize expected cumulative reward:

\[ J(\theta)= \mathbb E_{\tau\sim\pi_\theta} \left[\sum_{t=0}^{T}\gamma^t r_t\right] \]

This makes LunarLander a good example of a sequential decision-making problem.

#### **2. Environment mechanics**

LunarLander-v2 is a **2D physics-based control problem** implemented using Box2D. Unlike CartPole, where the agent mainly balances a pole, LunarLander requires coordinated control of position, velocity, and orientation while managing a landing maneuver.

There are three important parts:

1. Observation space — what the agent can see.
2. Action space — what the agent can control.
3. Reward function — what behavior the environment encourages.

##### **2.1 Observation space: 8 dimensions**

The observation is an 8-dimensional vector:

\[ s_t = [x,y,v_x,v_y,\theta,\omega,c_L,c_R] \]

| Index | Variable     | Meaning                  | Why it matters                   |
| ----- | ------------ | ------------------------ | -------------------------------- |
| 0     | \(x\)      | Horizontal position      | Distance from landing pad        |
| 1     | \(y\)      | Vertical position        | Height above landing area        |
| 2     | \(v_x\)    | Horizontal velocity      | Whether lander drifts sideways   |
| 3     | \(v_y\)    | Vertical velocity        | Whether lander descends too fast |
| 4     | \(\theta\) | Orientation angle        | Whether lander is tilted         |
| 5     | \(\omega\) | Angular velocity         | Whether lander is rotating       |
| 6     | \(c_L\)    | Left-leg ground contact  | Whether left leg touches ground  |
| 7     | \(c_R\)    | Right-leg ground contact | Whether right leg touches ground |

[Soft Actor Critic (Visualized) Part 2: Lunar Lander Example from Scratch in Torch - Hexo](https://images.openai.com/static-rsc-4/MwwiSEXIzAVj0iWtUZz0idn6AMwLrvtGVOtBAgkSq-ICirNcRd2jKUTe5KAhEWUrAub9OH15faVtEaK_V1ANaRF2K60KkmKIQcMzpclz4fTujvqSATTE73ZykfMSyZegFzEYnhWKgW60ENVUxcpoCrskCWrSHg27pffjpe0TBiA?purpose=inline)

[franciscormendes.github.io](https://franciscormendes.github.io/2025/02/28/soft-actor-critic-lunar-lander/?utm_source=chatgpt.com)

A few important observations:

- \(x\) and \(y\) describe the lander's relative position with respect to the landing pad.
- \(v_x\) and \(v_y\) describe its movement, not just where it is.
- \(\theta\) and \(\omega\) describe its orientation and rotation.
- \(c_L\) and \(c_R\) are binary indicators, usually 0 or 1.

Why do we need both position and velocity?

Imagine two landers at exactly the same position:

- Lander A is descending slowly.
- Lander B is descending rapidly.

Their positions are identical, but the correct control actions are very different. The second lander needs stronger braking.

This is why the state includes velocity information.

##### **2.2 Action space: four discrete actions**

For `LunarLander-v2`, the action space is:

\[ \mathcal A=\{0,1,2,3\} \]

| Action | Control                       | Physical effect            |
| ------ | ----------------------------- | -------------------------- |
| 0      | Do nothing                    | No engine fires            |
| 1      | Fire left orientation engine  | Applies rotational control |
| 2      | Fire main engine              | Produces upward thrust     |
| 3      | Fire right orientation engine | Applies rotational control |

[47.1. \[Code-OpenAI gym\] TD3 - LunarLanderContinuous-v2 - Deep Learning Bible - 5. Reinforcement Learning - 한글](https://images.openai.com/static-rsc-4/V_V4ljf7-CXTkJvX943PNazr0At8B9IuEJCyIvmR4NLKo7odrzxpe6xS0sL3nez9PhUjaUvCfMvKnpRFe2jfnxHGNkYVqyCUaUTXwtl37L8CVt2GLsB_VlqGCYCmAVBx6y3fc1f6brgLnZHLeSCstiIFmZpzMx40oizX_63ehas?purpose=inline)

The agent must learn when to:

- Fire the main engine to slow vertical descent.
- Use side engines to correct horizontal drift and orientation.
- Stop firing engines when additional thrust is unnecessary.

This is a **discrete-action control problem**.

Unlike HalfCheetah, which has six continuous action dimensions, LunarLander has only four possible actions at each step.

That makes it particularly suitable for a categorical policy:

\[ \pi_\theta(a_t\mid s_t) = \operatorname{Categorical} \left( \operatorname{softmax}(f_\theta(s_t)) \right) \]

If your actor network has a hidden layer of size 128 and three hidden layers, its output layer produces four logits:

\[ f_\theta(s_t)\in\mathbb R^4 \]

For a batch of \(B\) observations:

\[ \text{logits shape}=[B,4] \]

Then:

```
logits = actor(obs)  ### [B, 4]dist = torch.distributions.Categorical(logits=logits)actions = dist.sample()       ### [B]log_probs = dist.log_prob(actions)  ### [B]
```

Notice the contrast with HalfCheetah:

| Property            | HalfCheetah-v4             | LunarLander-v2         |
| ------------------- | -------------------------- | ---------------------- |
| Observation         | 17 dimensions              | 8 dimensions           |
| Action space        | Continuous                 | Discrete               |
| Action distribution | Gaussian                   | Categorical            |
| Actor output        | Action means               | Four action logits     |
| Action sampling     | `Normal.sample()`          | `Categorical.sample()` |
| Log probability     | Sum over action dimensions | One value per action   |

##### **2.3 Reward function: what does the agent optimize?**

The environment provides a reward at every step.

The reward encourages the lander to:

- Approach the landing pad.
- Reduce horizontal and vertical velocity.
- Maintain a near-horizontal orientation.
- Make contact with the ground using both legs.
- Avoid unnecessary engine usage.

The main components include:

| Event or behavior             | Reward effect        |
| ----------------------------- | -------------------- |
| Getting closer to landing pad | Positive             |
| Moving more slowly            | Positive             |
| Excessive tilt                | Negative             |
| Each leg contacting ground    | +10                  |
| Side engine firing            | -0.03 per frame      |
| Main engine firing            | -0.3 per frame       |
| Successful landing            | +100 terminal reward |
| Crash or leaving the viewport | -100 terminal reward |

The shaping reward is based on changes in a potential-like score involving position, velocity, orientation, and leg contact. It is not simply a fixed reward for being close to the landing pad.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://gymnasium.farama.org\&sz=32)

Gymnasium Documentation+1



This distinction matters: the agent is rewarded for making progress, not just for reaching a particular position.

#### **3. Episode termination and difficulty**

An episode ends when one of the following happens:

1. **Successful landing:** The lander comes to rest safely.
2. **Crash:** The lander collides with the surface in an unsuccessful landing.
3. **Leaves the viewport:** The lander moves outside the allowed horizontal region.
4. **Time limit:** The episode reaches its maximum allowed number of steps.

Your command specifies:

```
--ep_len 1000
```

So the maximum episode length in this experiment is 1,000 environment steps.

The Gym environment's reward threshold for considering the task solved is 200. Your assignment uses a slightly different deliverable criterion: achieve an evaluation average above 150 at least once during training.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://gymnasium.farama.org\&sz=32)

Gymnasium Documentation+1



#### **4. Why is LunarLander challenging?**

Although the environment has only eight observations and four actions, learning a good policy is not trivial.

Consider the following landing sequence:

**A simplified landing strategy**

1. **Initial descent**

   The lander starts high above the landing pad. It must estimate its position, velocity, and orientation.
2. **Horizontal correction**

   If \(v_x\) is too large, the agent must use side engines to reduce horizontal drift.
3. **Vertical braking**

   The main engine must reduce downward velocity before the lander reaches the ground.
4. **Orientation stabilization**

   The lander should approach the surface with a relatively small angle and angular velocity.
5. **Safe touchdown**

   Both legs should contact the ground without excessive impact velocity.

The difficulty is that these objectives interact.

For example, firing a side engine to correct horizontal movement also affects the lander's rotation. Correcting one aspect of the state can make another aspect worse.

This is exactly the type of problem where a learned policy can outperform a simple collection of independent rules.

#### **5. What does "noisy actions" mean in this assignment?**

This is worth distinguishing carefully.

There are two different sources of randomness:

**A. Policy stochasticity**

Your policy uses a categorical distribution:

\[ a_t\sim\operatorname{Categorical}(\pi_\theta(\cdot\mid s_t)) \]

For example:

| Action       | Probability |
| ------------ | ----------- |
| Do nothing   | 0.10        |
| Left engine  | 0.15        |
| Main engine  | 0.65        |
| Right engine | 0.10        |

The agent samples an action rather than always selecting the most likely one.

**B. Environment or action noise**

The assignment mentions a version with noisy actions. This may mean that the action received by the environment is perturbed or randomly altered, depending on the assignment's implementation.

That is different from ordinary stochastic policy sampling.

I would not assume the exact noise mechanism without inspecting your CS285 environment code. In particular, check whether the environment has a wrapper that modifies actions before calling the underlying LunarLander `step()` method.

Why does this matter for GAE?

If actions are noisy, the same policy can experience less predictable transitions and rewards. This makes it more important to estimate how much better or worse an action performed relative to the critic's prediction.

That is one reason this experiment is useful for studying the bias-variance trade-off controlled by \(\lambda\).

#### **6. Why LunarLander is a good environment for studying GAE**

Connect this to what you have already implemented in REINFORCE.

Your actor estimates:

\[ \pi_\theta(a_t\mid s_t) \]

Your critic estimates:

\[ V_\phi(s_t) \]

And GAE calculates:

\[ \hat A_t^{GAE} = \sum_{l=0}^{T-t-1} (\gamma\lambda)^l\delta_{t+l} \]

The advantage estimate determines how the actor updates its action probabilities:

\[ L_\pi(\theta)= -\frac{1}{N} \sum_t \log\pi_\theta(a_t\mid s_t) \hat A_t^{GAE} \]

The LunarLander task is particularly interesting because an action's consequences can emerge over multiple subsequent steps.

For example, a small horizontal correction early in the descent may influence whether the lander reaches the landing pad much later.

A one-step TD estimate may rely heavily on the critic to predict these consequences. A longer-horizon estimate incorporates more actual rewards.

This gives you a practical way to investigate the effect of \(\lambda\).

#### **7. Understanding the five experiments**

Your assignment keeps all other hyperparameters fixed and changes only \(\lambda\).

| Parameter             | Value                  | Meaning                            |
| --------------------- | ---------------------- | ---------------------------------- |
| Environment           | LunarLander-v2         | Discrete-action lander             |
| Episode length        | 1,000                  | Maximum steps per episode          |
| Discount \(\gamma\) | 0.99                   | Future reward discount             |
| Iterations            | 200                    | Training iterations                |
| Batch size            | 2,000                  | Training transitions per iteration |
| Evaluation batch      | 2,000                  | Evaluation transitions             |
| Hidden layers         | 3                      | Actor/critic architecture          |
| Hidden layer size     | 128                    | Units per hidden layer             |
| Actor learning rate   | 0.001                  | Policy optimizer learning rate     |
| Baseline              | Enabled                | Learned value function             |
| Reward-to-go          | Enabled                | Use future returns                 |
| GAE \(\lambda\)     | 0, 0.95, 0.98, 0.99, 1 | Experimental variable              |

The five settings represent different advantage-estimation strategies:

| \(\lambda\) | Interpretation          | Expected characteristic                                    |
| ------------- | ----------------------- | ---------------------------------------------------------- |
| 0             | One-step TD             | Strong dependence on critic                                |
| 0.95          | Short-to-medium horizon | More bootstrapping                                         |
| 0.98          | Longer horizon          | More sampled reward information                            |
| 0.99          | Very long horizon       | Less dependence on critic                                  |
| 1             | Monte Carlo-style       | Full future trajectory information, with terminal handling |

A useful theoretical detail: \(\lambda=1\) corresponds to Monte Carlo-style advantage estimation when the complete episode is available and terminal bootstrapping is handled correctly. With truncated rollouts, it can still bootstrap at the boundary.

#### **8. Recommended workflow**

Before launching all five experiments, I suggest checking your environment and implementation.

**Step 1 — Verify the environment**

Your current environment uses Gym 0.25.2. Check:

```python
import gym
import numpy as np

env = gym.make("LunarLander-v2")

obs = env.reset()

print("Observation shape:", obs.shape)
print("Observation space:", env.observation_space)
print("Action space:", env.action_space)
print("Initial observation:", obs)

action = env.action_space.sample()
next_obs, reward, done, info = env.step(action)

print("Action:", action)
print("Next observation shape:", next_obs.shape)
print("Reward:", reward)
print("Done:", done)
```

Expected:

```
Observation shape: (8,)
Action space: Discrete(4)
```

You may need the Box2D dependency installed for LunarLander.

**Step 2 — Verify your GAE implementation**

Check these details:

- TD residual uses \(r_t+\gamma V(s_{t+1})-V(s_t)\).
- The recursion runs backward.
- The recursion resets at episode boundaries.
- True terminal states do not bootstrap.
- Truncated rollouts use the final next-state value when appropriate.
- The actor receives advantages, while the critic is trained against return targets.

**Step 3 — Run the five experiments**

Keep all parameters fixed except `--gae_lambda` and the experiment name.

**Step 4 — Compare learning curves**

Don't compare only the final iteration. Compare:

- Maximum evaluation return.
- Final evaluation return.
- Number of iterations needed to reach 150.
- Stability of the learning curve.
- Variance across repeated runs.

**Step 5 — Interpret the results**

Your goal is not simply to identify the best \(\lambda\). It is to understand whether the critic's estimation error or the variance of sampled returns is the bigger obstacle in this task.

#### **9. Authoritative reference**

The environment's official documentation is useful when checking observation, action, reward, and termination details:

- [Gymnasium LunarLander documentation (v0.27.1)](https://gymnasium.farama.org/v0.27.1/environments/box2d/lunar_lander/?utm_source=chatgpt.com).
- [Gymnasium LunarLander source code](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/box2d/lunar_lander.py?utm_source=chatgpt.com).

One version caveat: newer Gymnasium releases use `LunarLander-v3` and have made changes to the environment. Your assignment explicitly uses `LunarLander-v2`, so use the installed Gym 0.25.2 implementation as the source of truth for your experiment.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://gymnasium.farama.org\&sz=32)

Gymnasium Documentation+1



**My suggested next step:** before running the experiments, share your `estimate_advantage()` implementation and the relevant environment wrapper that introduces action noise. We can verify both the GAE mathematics and the actual noise mechanism, avoiding a situation where you interpret experimental results based on an incorrect assumption.
