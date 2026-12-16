<!-- # **CS285 Lecture 7 — Value-Based RL: From Actor-Critic to Q-Learning** -->

This tutorial combines the two materials you provided:

- **Lecture slides (**`lec-7[1].pdf`**)** — the instructor's visual structure, diagrams, and key arguments.
- **Video-course transcript** — the spoken explanations, equations, algorithmic details, and examples that expand on the slides.

I'll follow the lecture's four-part structure, but add the mathematical derivations and implementation reasoning needed to understand *why* each algorithm works.

The central question of Lecture 7 is:

> Can we learn an optimal policy without explicitly learning a policy network?

The lecture's answer is yes: for discrete action spaces, we can learn a Q-function and derive the policy by taking its argmax.

The progression is:

- **Actor-Critic**： Actor selects actions; critic evaluates them.

Remove the actor

- **Implicit greedy policy**： \(\pi(s)=\arg\max_a Q(s,a)\)

Understand the underlying theory

- **Policy Iteration and Dynamic Programming**： 
Policy evaluation + policy improvement

Replace tables with neural networks

- **Fitted Q-Iteration**： Learn Q-values from sampled transitions.

- **Online Q-Learning / Deep Q-Learning**

Combine experience collection, replay, regression, and exploration.

**A note on source fidelity:** The sections below distinguish what the lecture presents from additional explanations I provide to make the mathematics and engineering implications explicit. The lecture ends by warning that the basic neural-network implementation will probably not work reliably; the stabilization techniques are developed in the next lecture, not fully taught here.&#x20;




# **Part 1. Actor-Critic Without the Actor**

*Slides 2–4*

## **1.1 Why remove the actor?**

Let's recall the architecture from the previous policy-gradient lectures.

In actor-critic, we maintain two function approximators:

| Component | Function                               | Output              |
| --------- | -------------------------------------- | ------------------- |
| Actor     | \(\pi_\theta(a\mid s)\)             | Action distribution |
| Critic    | \(Q_\phi(s,a)\) or \(V_\phi(s)\) | Value estimate      |

The actor learns how to select actions. The critic learns how good those actions or states are.

For example, in a discrete-action environment with four possible actions, the actor might output:

\[ \pi_\theta(a\mid s) = [0.1,\;0.2,\;0.6,\;0.1] \]

The actor samples an action from this distribution.

But suppose the critic already estimates the quality of every action:

\[ Q_\phi(s,\cdot) = [2.1,\;3.5,\;8.2,\;1.4] \]

Why do we need a separate actor?

We could simply choose:

\[ a^*=\arg\max_a Q_\phi(s,a) \]

The critic already contains enough information to select the best action.

This is the motivation behind value-based RL.

## **1.2 Deriving the implicit policy**

For a discrete action space, define a deterministic policy using the Q-function:

\[ \pi_Q(a\mid s)= \begin{cases} 1 & a=\arg\max_{a'}Q(s,a')\\ 0 & \text{otherwise} \end{cases} \]

This is called an **implicit policy**: we do not need a separate neural network to represent it.

Now recall the off-policy actor-critic target:

\[ y_i = r_i+ \gamma \mathbb E_{a'\sim\pi_\theta(\cdot\mid s'_i)} [Q_\phi(s'_i,a')] \]

If the policy is deterministic and greedy with respect to Q:

\[ a'^*=\arg\max_{a'}Q_\phi(s'_i,a') \]

then:

\[ \mathbb E_{a'\sim\pi_Q} [Q_\phi(s'_i,a')] = Q_\phi(s'_i,a'^*) \]

Therefore:

\[ \boxed{ y_i=r_i+\gamma\max_{a'}Q_\phi(s'_i,a') } \]

We have replaced the expectation over the actor's action distribution with a maximum over available actions.

The separate actor network is no longer needed.

## **1.3 From this target to Q-learning**

The algorithm now has three main operations:

1. Collect a transition \((s,a,r,s')\).
2. Calculate a target using the maximum next-state Q-value.
3. Update the Q-network to make its prediction closer to that target.

The loss is:

\[ \boxed{ \mathcal L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \left[ Q_\theta(s_i,a_i)-y_i \right]^2 } \]

where:

\[ y_i=r_i+\gamma\max_{a'}Q_\theta(s'_i,a') \]

This is a regression problem: the network predicts a scalar Q-value, and the target provides a training signal.

**Important distinction:** The Q-network is not directly trained to output the correct action. It is trained to estimate action values. The action is selected afterward by taking the argmax.

## **1.4 Why is this off-policy?**

Consider a transition:

\[ (s_t,a_t,r_t,s_{t+1}) \]

Suppose the agent actually took action LEFT at \(s_t\). At the next state, it might take RIGHT because of an exploration policy.

But the Q-learning target is:

\[ y_t = r_t+\gamma\max_{a'}Q_\theta(s_{t+1},a') \]

The target does not care which action the behavior policy actually takes at the next state. It assumes the agent will choose the best action according to Q.

This is the defining off-policy idea:

- **Behavior policy:** Collects experience.
- **Target policy:** Defines the behavior whose value we are learning.

In Q-learning, the target policy is greedy with respect to Q, while the behavior policy may be exploratory.

## **1.5 Replay buffer**

The lecture reviews replay-buffer-based training.

[Basics of Reinforcement Learning for LLMs](https://images.openai.com/static-rsc-4/oMXcHTiJ_hYfwivwP6lt017ioGpe_Ry6RoIUwyfFhz4r15H3wShGqer_EhTbZ-ROeWunX9yOmGeGyh43A6H2tWWm_Rr8f3v7VONTjQRNaQgi5z1CcbPPnhd6GPZ4pzm7Oq9ORm4lVUp4Ahl-1qfD3U9zwR_Rxt4D3VcHM4HyFr0?purpose=inline)

[cameronrwolfe.substack.com](https://cameronrwolfe.substack.com/p/basics-of-reinforcement-learning?utm_source=chatgpt.com)

A replay buffer stores transitions:

\[ \mathcal B = \{(s_i,a_i,r_i,s'_i)\}_{i=1}^{N} \]

Instead of training only on the most recent transition, we randomly sample a mini-batch:

\[ \{(s_i,a_i,r_i,s'_i)\}_{i=1}^{B} \sim\mathcal B \]

Why?

- It reuses past experience.
- It reduces the correlation between consecutive training samples.
- It allows learning from transitions collected by older behavior policies.
- It improves data efficiency.

The transcript mentions a ring buffer with a capacity that might be around one million transitions, and mini-batches such as 64 or 128. These are illustrative engineering choices, not universal requirements.

**A useful observation from the lecture:** If the replay buffer capacity is one, the algorithm uses only the latest transition. It loses the usual benefit of replay and behaves like an online, single-sample update.

# **Part 2. Policy Iteration and Dynamic Programming**

*Slides 5–9*

This section answers a deeper question:

> Where does Q-learning come from mathematically?

The lecture moves from the practical algorithm back to dynamic programming, where we assume we know the environment's transition dynamics.

## **2.1 Generalized Policy Iteration**

The basic idea is to alternate two processes:

**1. Policy Evaluation**

Given a policy \(\pi\), estimate its value function:

\[ V^\pi(s) \]

**2. Policy Improvement**

Improve the policy using the estimated values:

\[ \pi'(s)=\arg\max_a Q^\pi(s,a) \]

Repeat evaluation and improvement until the policy stops improving.

This is the general idea behind policy iteration.

It connects directly to the policy-gradient methods you studied earlier:

- Policy gradients directly update the policy parameters.
- Policy iteration evaluates a policy and then explicitly improves it.
- Value-based RL will eventually derive the policy directly from the value function.

## **2.2 Bellman expectation equation**

For a fixed policy \(\pi\), the state-value function is:

\[ V^\pi(s) = \mathbb E_\pi \left[ \sum_{t=0}^{\infty}\gamma^t r_t \mid s_0=s \right] \]

Decompose the return:

\[ G_t=r_t+\gamma G_{t+1} \]

Taking expectations gives:

\[ V^\pi(s) = \mathbb E_\pi [r_t+\gamma V^\pi(s_{t+1})\mid s_t=s] \]

If the transition model is known:

\[ \boxed{ V^\pi(s) = \sum_a\pi(a\mid s) \left[ R(s,a)+ \gamma\sum_{s'}P(s'\mid s,a)V^\pi(s') \right] } \]

This is the Bellman expectation equation.

Let's understand the two sums:

- The outer sum averages over actions selected by policy \(\pi\).
- The inner sum averages over possible next states generated by the environment.

Both are expectations.

## **2.3 What does dynamic programming mean here?**

Suppose we have a small GridWorld:

- 16 possible states.
- 4 possible actions.
- Known transition probabilities.
- Known reward function.

We can store the value of each state in a table.

For a fixed policy, repeatedly apply the Bellman expectation update:

\[ V_{k+1}(s) = \sum_a\pi(a\mid s) \left[ R(s,a)+ \gamma\sum_{s'}P(s'\mid s,a)V_k(s') \right] \]

At each iteration, the new value estimate uses the previous iteration's values.

This is called a Bellman backup.

[Lecture 3 - Dynamic Programming in RL Notes - Omkar Ranadive](https://images.openai.com/static-rsc-4/SBWcpwuguYyEmvky2TwAgnZJEdhJgq6s4orAWoLTSVResFQR5aAvGLJpqFXR2UPsKiK0FdT-bVEcNBGFzgXn4onVkvwLVJilwmqSkIJJvSvaLmF0-3np6xmHpvvv6j1Zs2ryPFBRSP2AEhEdVrwb3qlQh2imUBw-VwTpMg6itQU?purpose=inline)

[omkar-ranadive.github.io](https://omkar-ranadive.github.io/posts/rl-l3-ds?utm_source=chatgpt.com)

The crucial point is that we do not need to sample a transition from the environment. We can enumerate all possible next states because \(P(s'\mid s,a)\) is known.

## **2.4 Why does the discount factor matter?**

The lecture assumes:

\[ 0\leq\gamma<1 \]

If rewards are bounded:

\[ |R(s,a)|\leq R_{\max} \]

then the magnitude of the return is bounded by:

\[ |G_t| \leq R_{\max} + \gamma R_{\max} + \gamma^2R_{\max}+\cdots \]

Using the geometric series:

\[ \boxed{ |V^\pi(s)|\leq\frac{R_{\max}}{1-\gamma} } \]

This bound is important because it helps establish that the Bellman evaluation operator is a contraction under the standard discounted MDP assumptions.

A contraction means repeated application moves value estimates toward a unique fixed point.

## **2.5 Policy iteration versus value iteration**

Policy iteration performs two separate operations:

**Policy evaluation**

\[ V^\pi(s) \leftarrow \mathbb E_\pi [r+\gamma V^\pi(s')] \]

**Policy improvement**

\[ \pi'(s) = \arg\max_a \left[ R(s,a)+ \gamma\sum_{s'}P(s'\mid s,a)V^\pi(s') \right] \]

The lecture then asks: Can we simplify this?

Yes. Instead of fully evaluating the current policy before improving it, directly insert the maximum into the value update:

\[ \boxed{ V_{k+1}(s) = \max_a \left[ R(s,a)+ \gamma\sum_{s'}P(s'\mid s,a)V_k(s') \right] } \]

This is **Value Iteration**.

The two conceptual operations—evaluation and improvement—are combined into one update.

Notice that value iteration does not need to store a policy table. Once the values converge, we can extract a greedy policy:

\[ \pi^*(s) = \arg\max_a \left[ R(s,a)+ \gamma\sum_{s'}P(s'\mid s,a)V^*(s') \right] \]

## **2.6 A mathematical connection worth remembering**

There are two different Bellman operators:

**Policy evaluation operator**

\[ (T^\pi V)(s) = \mathbb E_{a\sim\pi,s'} [r+\gamma V(s')] \]

**Bellman optimality operator**

\[ (T^*V)(s) = \max_a\mathbb E_{s'\mid s,a} [r+\gamma V(s')] \]

The first evaluates a fixed policy. The second searches for the optimal policy.

This is the mathematical reason that policy evaluation uses an expectation over actions, while optimality uses a maximum over actions.

# **Part 3. Fitted Value Iteration and Fitted Q-Iteration**

*Slides 10–14*

This is the most important transition in the lecture from classical dynamic programming to modern deep RL.

## **3.1 The curse of dimensionality**

Tabular value iteration works well when the state space is small.

But consider an image input:

\[ 200\times200\times3 \]

with 255 possible values per channel.

The theoretical number of possible states is:

\[ 255^{200\times200\times3} \]

This is astronomically large.

We cannot store a value for every possible state.

The solution is function approximation:

\[ V_\theta(s)\approx V^*(s) \]

or:

\[ Q_\theta(s,a)\approx Q^*(s,a) \]

A neural network generalizes across states instead of memorizing a separate value for every state.

## **3.2 Fitted Value Iteration (FVI)**

Start with the Bellman optimality equation:

\[ V^*(s) = \max_a \left[ R(s,a)+ \gamma\mathbb E_{s'\mid s,a}V^*(s') \right] \]

Replace the exact value function with a neural network:

\[ V_\theta(s) \]

For sampled states \(s_i\), compute targets:

\[ \boxed{ y_i = \max_a \left[ R(s_i,a)+ \gamma\mathbb E_{s'\mid s_i,a} V_\theta(s') \right] } \]

Then fit the network:

\[ \boxed{ \theta \leftarrow \arg\min_\theta \sum_i \left(V_\theta(s_i)-y_i\right)^2 } \]

This is a supervised regression problem.

The target comes from applying the Bellman optimality backup using the current value estimate.

## **3.3 Why does FVI need the transition model?**

Look carefully at the target:

\[ y_i= \max_a \left[ R(s_i,a)+ \gamma\mathbb E_{s'\mid s_i,a}V_\theta(s') \right] \]

For each candidate action \(a\), we need to calculate the expected value of its possible next states.

That requires:

\[ P(s'\mid s_i,a) \]

If the transition dynamics are unknown, we cannot directly calculate this expectation.

We could collect samples by executing different actions, but then we need a way to estimate the outcomes of candidate actions. The lecture returns to this problem on slide 12.

## **3.4 The key trick: use Q instead of V**

The lecture asks:

> Can we do the max trick again, but avoid knowing the transition dynamics?

The answer is to use a Q-function.

Recall:

\[ Q(s,a) = \text{expected return after taking action }a\text{ at state }s \]

The Bellman optimality equation for Q is:

\[ \boxed{ Q^*(s,a) = R(s,a)+ \gamma\mathbb E_{s'\mid s,a} \left[ \max_{a'}Q^*(s',a') \right] } \]

Now suppose we have sampled a transition:

\[ (s_i,a_i,r_i,s'_i) \]

We can directly calculate a sample target:

\[ \boxed{ y_i=r_i+\gamma\max_{a'}Q_\theta(s'_i,a') } \]

We do not need to know \(P(s'\mid s,a)\).

Why?

Because the sampled transition already gives us the actual next state \(s'_i\).

We evaluate the Q-network at that state and take the maximum over candidate actions.

This is the central idea of **Fitted Q-Iteration (FQI)**.

## **3.5 Fitted Q-Iteration algorithm**

**Input:** Dataset of transitions

\[ \mathcal D=\{(s_i,a_i,r_i,s'_i)\}_{i=1}^N \]

**Step 1 — Collect samples**

Interact with the environment using an exploration policy.

**Step 2 — Compute targets**

\[ y_i=r_i+\gamma\max_{a'}Q_\theta(s'_i,a') \]

**Step 3 — Fit Q-network**

\[ \theta\leftarrow \arg\min_\theta \sum_i \left(Q_\theta(s_i,a_i)-y_i\right)^2 \]

**Step 4 — Repeat**

Collect more data and repeat the regression process.

## **3.6 Two Q-network architectures**

For discrete action spaces, there are two common architectures.

**Architecture A: State-action input**

\[ Q_\theta(s,a)\rightarrow\text{one scalar} \]

The network receives both state and action.

For four actions, calculating all Q-values requires four forward passes:

\[ Q_\theta(s,a_1),\ldots,Q_\theta(s,a_4) \]

**Architecture B: State-only input, vector output**

\[ Q_\theta(s) \rightarrow [Q(s,a_1),Q(s,a_2),Q(s,a_3),Q(s,a_4)] \]

One forward pass returns all action values.

[Deep Q Learning: A Deep Reinforcement Learning Algorithm | by Renu Khandelwal | Medium](https://images.openai.com/static-rsc-4/YlENiPpFNi94goxs50KXCKaYZ-yy2UPc3quvuTvFiyq6Yj66-W500eiQCPf45fPxETNQmjdZI6fVsoyl07nL_YUOPuvlegTOrv6kLJzTVSg5d0kE5RhM7sPTufiKjhKnLazE4Dzu3Wrpb-xyaKis61tFkWWbuAdrxFF1mI5_ExQ?purpose=inline)

[arshren.medium.com](https://arshren.medium.com/deep-q-learning-a-deep-reinforcement-learning-algorithm-f1366cf1b53d?utm_source=chatgpt.com)

The lecture strongly favors Architecture B for discrete action spaces because the maximum over next-state actions can be computed in one forward pass.

For example:

```
q_values = q_network(next_obs)  # [batch_size, num_actions]next_q = q_values.max(dim=1).values
```

## **3.7 Why can FQI use off-policy samples?**

This is one of the lecture's important observations.

Suppose our dataset was collected using a behavior policy \(\beta\):

\[ \mathcal D\sim\beta \]

But the target is:

\[ y_i=r_i+\gamma\max_{a'}Q_\theta(s'_i,a') \]

The target does not depend on \(\beta\).

We can therefore learn from transitions collected by policies other than the greedy target policy.

This is why Q-learning is naturally off-policy.

The lecture highlights three properties of this approach:

- It works with off-policy samples.
- It needs only one network, without a separate actor and its policy-gradient estimator.
- With nonlinear function approximation, it has no general convergence guarantee.





# **Part 4. Back to Q-Learning**

*Slides 15–20*

We now have the ingredients to understand Q-learning as an algorithm rather than just a Bellman equation.

## **4.1 What is Q-learning optimizing?**

The lecture asks this explicitly on slide 17.

Fitted Q-Iteration minimizes the following objective:

\[ \boxed{ \mathcal E_{\text{Bellman}}(\theta) = \mathbb E_{(s,a,r,s')\sim\mathcal B} \left[ \left( Q_\theta(s,a) - \left[ r+\gamma\max_{a'}Q_\theta(s',a') \right] \right)^2 \right] } \]

This is the **Mean Squared Bellman Error (MSBE)** as presented in the lecture.

Let's examine its structure.

Define:

\[ \delta_\theta = Q_\theta(s,a) - \left[r+\gamma\max_{a'}Q_\theta(s',a')\right] \]

Then:

\[ \mathcal E_{\text{Bellman}}(\theta) = \mathbb E[\delta_\theta^2] \]

The network is trying to make its current estimate consistent with its one-step Bellman target.

There is a subtle issue here:

\[ \underbrace{Q_\theta(s,a)}_{\text{prediction}} \qquad \underbrace{r+\gamma\max_{a'}Q_\theta(s',a')}_{\text{target}} \]

**Both sides depend on the same parameters&#x20;**\(\theta\)**.**

This makes it different from ordinary supervised regression, where the target is usually fixed independently of the model being trained.

### **What happens if the Bellman error is zero?**

If the Bellman equation is satisfied exactly for every state-action pair:

\[ Q(s,a) = r+\gamma\mathbb E_{s'}[\max_{a'}Q(s',a')] \]

then \(Q\) is a fixed point of the Bellman optimality operator.

Under the standard discounted MDP assumptions, the Bellman optimality operator has a unique fixed point:

\[ Q=Q^* \]

This is the theoretical foundation of Q-learning.

However, there is an important distinction:

- Zero *expected Bellman residual everywhere* implies the correct fixed point under the stated assumptions.
- Low empirical loss on a finite replay buffer does not establish that the learned network equals \(Q^*\).

The second situation is what we encounter in practical deep RL.

## **4.2 Why neural networks make convergence difficult**

In tabular Q-learning, each state-action pair can have its own independent value.

A neural network is different: its parameters are shared across many states and actions.

Updating the prediction for one transition can change predictions for many other transitions.

The lecture emphasizes that most of the theoretical guarantees are lost when we leave the tabular setting and use nonlinear function approximation.

Three difficulties are especially important:

1. **Approximation error:** The network may not have enough capacity to represent \(Q^*\).
2. **Sampling error:** The replay buffer contains only a finite and potentially biased collection of transitions.
3. **Moving targets:** The target itself changes whenever the network parameters change.

This explains why simply minimizing the Bellman error with a neural network does not guarantee convergence.

We will return to this issue when studying DQN stabilization.

## **4.3 Online Q-learning**

Fitted Q-Iteration works with a dataset and repeatedly fits the network.

The lecture now considers a simpler online version.

For every new transition:

\[ (s_t,a_t,r_t,s_{t+1}) \]

calculate:

\[ y_t= r_t+\gamma\max_{a'}Q_\theta(s_{t+1},a') \]

Then update:

\[ \boxed{ \theta \leftarrow \theta- \alpha\nabla_\theta \left[ Q_\theta(s_t,a_t)-y_t \right]^2 } \]

Here:

- \(\alpha\) is the learning rate.
- \(Q_\theta(s_t,a_t)\) is the current prediction.
- \(y_t\) is the bootstrapped target.

The online algorithm can be viewed as a special case of fitted Q-iteration:

- Dataset size \(N=1\).
- Gradient steps per update \(K=1\).

This is the lecture's conceptual connection between batch-style fitted iteration and online Q-learning.

## **4.4 A critical implementation detail: stop-gradient**

There is an important practical detail that the transcript's simplified gradient equation does not fully spell out.

In standard Q-learning implementations, we treat the target as a constant during the gradient update.

Mathematically:

\[ y_t= r_t+\gamma\max_{a'}Q_\theta(s_{t+1},a') \]

But when differentiating the loss, we use:

\[ \mathcal L(\theta) = \left(Q_\theta(s_t,a_t)-\operatorname{stopgrad}(y_t)\right)^2 \]

This is called a **semi-gradient** update.

Why?

We want to adjust the prediction at the current state-action pair toward the target. We do not want gradients to flow through the target network computation in this basic update.

In PyTorch:

```python
# Calculate the target without tracking gradients.
with torch.no_grad():
    next_q = q_network(next_obs).max(dim=1).values
    target = rewards + gamma * next_q

# Calculate current predictions.
all_q = q_network(obs)

# Select Q(s, a) for the actions actually taken.
q_pred = all_q.gather(
    dim=1,
    index=actions.long().unsqueeze(1)
).squeeze(1)

# Regression loss.
loss = torch.nn.functional.mse_loss(q_pred, target)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

The important operation is:

```
q_pred = all_q.gather(    dim=1,    index=actions.long().unsqueeze(1)).squeeze(1)
```

Suppose:

```
all_q.shape == (64, 4)actions.shape == (64,)
```

The network outputs four action values for each of 64 observations.

But each transition contains only one action that was actually taken.

`gather` selects the corresponding Q-value from each row, producing:

```
q_pred.shape == (64,)
```

We then regress only those selected values against the Bellman targets.

**Terminal-state qualification:** For episodic tasks, the target should normally mask out future value when the transition is truly terminal:

\[ \boxed{ y_t= r_t+ \gamma(1-\text{terminated}_t) \max_{a'}Q_\theta(s_{t+1},a') } \]

This is a practical implementation refinement. Be careful not to treat every time-limit truncation as a true terminal state; the distinction matters for bootstrapping.

## **4.5 Why do we need exploration?**

Suppose we use a randomly initialized Q-network.

At a state \(s\), it outputs:

\[ Q_\theta(s,\cdot)=[0.2,\;0.8,\;-0.1,\;0.3] \]

A purely greedy policy selects action 2:

\[ a=\arg\max_a Q_\theta(s,a) \]

But the values are initially random. There is no reason to believe action 2 is actually the best action.

If the agent always chooses the current maximum, it may never discover better actions.

This is the exploration problem.

The lecture introduces two action-space exploration strategies.

### **A. Epsilon-greedy**

With probability \(1-\epsilon\), choose the greedy action.

With probability \(\epsilon\), choose a random action.

\[ a_t= \begin{cases} \arg\max_a Q_\theta(s_t,a), & \text{with probability }1-\epsilon\\ \text{random action}, & \text{with probability }\epsilon \end{cases} \]

For example, if:

\[ \epsilon=0.1 \]

then:

- 90% of the time, choose the greedy action.
- 10% of the time, explore randomly.

An implementation:

```
import numpy as npdef epsilon_greedy(q_values, epsilon):    if np.random.rand() < epsilon:        return np.random.randint(len(q_values))    return int(np.argmax(q_values))
```

One detail: if there are four actions, the greedy action can also be selected during the random branch. The probability of selecting it is therefore:

\[ 1-\epsilon+\frac{\epsilon}{4} \]

Each other action has probability:

\[ \frac{\epsilon}{4} \]

### **B. Boltzmann exploration**

Instead of selecting random actions uniformly, use a softmax distribution over Q-values:

\[ \boxed{ \pi(a\mid s) = \frac{ \exp(Q_\theta(s,a)/\tau) }{ \sum_{a'}\exp(Q_\theta(s,a')/\tau) } } \]

Here, \(\tau\) is the temperature.

- Low \(\tau\): Concentrate probability on high-Q actions.
- High \(\tau\): Make the distribution more uniform.

For example:

\[ Q(s,\cdot)=[1,2,5] \]

At low temperature, the third action receives most of the probability.

At high temperature, the probability distribution becomes more uniform.

**Why might Boltzmann exploration be preferable?**

Suppose:

\[ Q(s,\cdot)=[5,4,-10^9] \]

Epsilon-greedy exploration can still select the catastrophic third action during its random branch.

Softmax exploration gives that action a probability extremely close to zero.

This is the distinction emphasized in the lecture transcript.

## **4.6 Action-space versus state-space exploration**

There is one more important point on slide 19.

Epsilon-greedy and Boltzmann exploration change which actions the agent selects.

They are both **action-space exploration** methods.

But imagine a game where reaching a valuable state requires a sequence of 20 specific actions.

If each action must be selected randomly, the probability of executing the entire sequence can become extremely small.

For example, with four equally likely actions:

\[ P(\text{correct sequence}) = \left(\frac14\right)^{20} \]

This is why random action selection alone is insufficient for many difficult exploration problems.

More advanced methods introduce structured exploration, such as:

- Intrinsic reward.
- Novelty bonuses.
- Count-based exploration.
- Curiosity-driven exploration.

The lecture mentions these as future topics rather than developing them in detail.

# **5. Bringing Everything Together: Deep Q-Learning Workflow**

*Slide 20*

The final slide combines the components into one algorithm.

## **Deep Q-Learning training loop**

1. **Collect a transition**

   Use epsilon-greedy or Boltzmann exploration.

   \[ (s_t,a_t,r_t,s_{t+1}) \]
2. **Store the transition**

   Append it to replay buffer \(\mathcal B\).
3. **Sample a mini-batch**

   \[ \{(s_i,a_i,r_i,s'_i)\}_{i=1}^{B} \]
4. **Calculate Bellman targets**

   \[ y_i=r_i+\gamma\max_{a'}Q_\theta(s'_i,a') \]

   Apply terminal masking where appropriate.
5. **Calculate current Q predictions**

   \[ \hat q_i=Q_\theta(s_i,a_i) \]
6. **Update the network**

   \[ \mathcal L(\theta) = \frac1B\sum_i(\hat q_i-y_i)^2 \]
7. **Repeat**

   Collect more experience and continue training.

The complete algorithm combines four ideas:

| Component          | Purpose                                  |
| ------------------ | ---------------------------------------- |
| Q-network          | Approximate the action-value function    |
| Bellman target     | Provide a bootstrapped learning target   |
| Replay buffer      | Reuse and decorrelate experience         |
| Exploration policy | Collect sufficiently diverse transitions |

## **Why does the lecture end with a warning?**

The final slide explicitly says:

> If you try to code this up, it almost certainly won't work.

This is an important warning, not a joke.

The basic algorithm combines:

- Function approximation.
- Bootstrapping.
- Off-policy learning.

Together, these are commonly associated with the **deadly triad**.

The combination can cause instability or divergence.

The lecture promises to address this in the next session.

The next lecture's stabilization ideas include target networks and Double Q-learning. These should be understood as responses to problems exposed by the basic Q-learning algorithm, not as arbitrary engineering tricks.



粘贴的文本 (1)(4).txt

lec-7[1].pdf



# **6. Compare Value-Based RL with Policy Gradients**

You have already studied REINFORCE, baselines, and GAE. This comparison is particularly useful because Lecture 7 changes the learning paradigm.

| Dimension            | Policy Gradient (REINFORCE)                             | Value-Based Q-Learning                               |
| -------------------- | ------------------------------------------------------- | ---------------------------------------------------- |
| Learns               | Policy \(\pi_\theta(a\mid s)\)                       | Q-function \(Q_\theta(s,a)\)                      |
| Action selection     | Sample from policy                                      | Greedy argmax, often with exploration                |
| Main learning signal | Policy gradient                                         | Bellman target                                       |
| Typical loss         | Negative log probability weighted by return/advantage   | TD regression loss                                   |
| Bootstrapping        | Not required by vanilla REINFORCE                       | Yes                                                  |
| Off-policy data      | Requires appropriate correction or an off-policy method | Naturally supports off-policy learning               |
| Continuous actions   | Naturally supported                                     | Direct argmax can be difficult                       |
| Main challenge       | High variance in gradient estimates                     | Bootstrapping and function-approximation instability |

## **One deeper connection**

In REINFORCE, you learned:

\[ \nabla_\theta J(\theta) = \mathbb E \left[ \nabla_\theta\log\pi_\theta(a\mid s)G_t \right] \]

The policy is directly optimized.

In Q-learning, the policy is implicit:

\[ \pi(s)=\arg\max_a Q_\theta(s,a) \]

We optimize the Q-function, and the policy emerges from its predictions.

This difference is fundamental.

**Policy gradient:** Learn how to act directly.

**Value-based RL:** Learn how good each action is, then choose the best one.

There is also a practical limitation: direct argmax is easy for discrete actions, but difficult for continuous action spaces. For continuous control tasks such as HalfCheetah, maximizing a neural Q-function over all possible actions can be an expensive optimization problem. This is one reason actor-critic algorithms remain important.

# **7. Practical Lab: Implement a Minimal DQN Update**

Let's turn the lecture into something you can experiment with.

## **Objective**

Implement the core Q-learning update for a discrete-action environment, without introducing target networks yet.

## **Step 1 — Define the Q-network**

```
import torch
import torch.nn as nn

class QNetwork(nn.Module):
    def __init__(self, obs_dim, num_actions):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )

    def forward(self, obs):
        return self.net(obs)
```

The output shape is:

\[ [B,|\mathcal A|] \]

Each row contains the Q-values for one observation.

## **Step 2 — Calculate the Bellman target**

```
def compute_td_target(
    rewards,
    next_obs,
    terminated,
    q_network,
    gamma,
):
    with torch.no_grad():
        next_q_values = q_network(next_obs)

        next_q_max = next_q_values.max(dim=1).values

        target = rewards + (
            gamma
            * (1.0 - terminated.float())
            * next_q_max
        )

    return target
```

Notice that the target is detached from the gradient computation.

## **Step 3 — Calculate the regression loss**

```
def compute_q_loss(
    obs,
    actions,
    targets,
    q_network,
):
    q_values = q_network(obs)

    q_selected = q_values.gather(
        dim=1,
        index=actions.long().unsqueeze(1),
    ).squeeze(1)

    return nn.functional.mse_loss(
        q_selected,
        targets,
    )
```

## **Step 4 — Perform the update**

```
q_network = QNetwork(obs_dim, num_actions)
optimizer = torch.optim.Adam(
    q_network.parameters(),
    lr=1e-3,
)

targets = compute_td_target(
    rewards,
    next_obs,
    terminated,
    q_network,
    gamma=0.99,
)

loss = compute_q_loss(
    obs,
    actions,
    targets,
    q_network,
)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

This is an educational implementation of the basic update. It is not yet a complete, stabilized DQN system.

## **Step 5 — Experiments**

Try these experiments in CartPole:

| Experiment | Change                          | What to observe                        |
| ---------- | ------------------------------- | -------------------------------------- |
| A          | \(\epsilon=0\)                | Does greedy-only exploration fail?     |
| B          | \(\epsilon=0.1\)              | Does exploration improve learning?     |
| C          | \(\epsilon\) decays over time | Does the agent learn to exploit later? |
| D          | Remove replay buffer            | Does training become less stable?      |
| E          | Change learning rate            | How does update size affect stability? |

Use multiple random seeds. A single successful run is not strong evidence that an RL algorithm is reliable.

# **8. Key Takeaways**

Let's reduce the entire lecture to six ideas.

1. **Value-based RL removes the separate actor.** For discrete actions, a greedy policy can be derived from the Q-function.
2. **Policy iteration provides the theoretical foundation.** It alternates between evaluating a policy and improving it.
3. **Value iteration combines evaluation and improvement.** It applies the Bellman optimality operator directly.
4. **Fitted Q-Iteration avoids needing a known transition model.** Sampled transitions provide next states, and Q-values allow us to evaluate candidate actions without simulating them.
5. **Q-learning is off-policy.** The behavior policy collects data, while the Bellman target assumes greedy future actions.
6. **Deep Q-learning is not automatically stable.** Replay buffers and exploration help, but the combination of function approximation, bootstrapping, and off-policy learning creates additional difficulties.

# **9. Knowledge Check**

These questions test whether you understand the reasoning rather than just recognize the formulas.

**Lecture 7 quiz**

0 / 5 answered

**1. Why can we remove the actor in discrete-action Q-learning?**

Because Q-values directly provide a probability distribution.

Because we can select the action with the highest Q-value using argmax.

Because the critic no longer needs training.

**2. Why does Fitted Value Iteration require knowledge of transition dynamics?**

It must calculate the expected next-state value for each candidate action.

It must calculate the policy gradient.

It must know the replay-buffer sampling probability.

**3. Why can Fitted Q-Iteration learn from off-policy transitions?**

Because it ignores rewards.

Because the target uses the greedy maximum over next-state actions, not the behavior policy's next action.

Because the replay buffer makes every sample on-policy.

**4. What is the key instability in the basic neural Q-learning loss?**

The target depends on the same parameters as the prediction.

The network has no activation functions.

The replay buffer always contains terminal states.

**5. Why is direct Q-learning less convenient for continuous action spaces?**

Continuous actions cannot have rewards.

The argmax over an uncountable action space is generally a difficult optimization problem.

Q-functions only work with images.

Check answersReset

# **10. What to study next**

I recommend following the lecture sequence rather than jumping straight into implementation optimizations:

1. **Consolidate the Bellman equations:** Derive the expectation and optimality equations for both \(V\) and \(Q\), including why the maximum appears.
2. **Implement tabular Q-learning:** Use a small GridWorld to compare policy iteration, value iteration, and Q-learning.
3. **Implement basic DQN:** Add a replay buffer and train on CartPole.
4. **Study the next lecture:** Understand target networks and Double Q-learning, then investigate why the basic algorithm can diverge.

The most important conceptual transition in Lecture 7 is this:

\[ \boxed{ \text{Learn a policy} \quad\longrightarrow\quad \text{Learn action values and derive a policy} } \]

Once that distinction is clear, the progression from dynamic programming to Fitted Q-Iteration and finally to Q-learning becomes much easier to reason about.