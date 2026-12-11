# Ask, Verify, Teach: Deep RL
- Pair number: 1
- Partner 1: Leonard John T. Corpuz, Student ID: 2023-3411, AI Tool: Gemini
- Partner 2: Bryle Jared R. Fantilanan, 2023-0044, Claude 

## Warm-up (each partner, before comparing)
Partner 1:
- W1 - A reinforcement agent gets a juicy reward or a really bad punishment.
- W2 - 0
- W3 - Personally I would go through the middle and longer path. A 10% chance is still quite high to slip, I would rather take the safer route even though it would take longer.

Partner 2: 
- W1: A reinforcement learning agent gets either a reward or a penalty.
- W2: 0
- W3: I would rather walk a longer path, since 10% is still a considerable amount.

## Station A (Partner 1)

Explore:
- A1 - The robot reached the trophy at Episode 8. It reached the trophy in 10 of the last 10 at Episode 33. The final route takes 16 steps.
- A2 - Trajectory: S₀, A₀, R₁, S₁, A₁, R₂, S₂, A₂, R₃, S₃, A₃, R₄, S₄, A₄, R₅, S₅ | Total Reward: 16
- A3 The γ where the agent switches is between 0.83 and 0.84. At γ = 0.8: G(snack) = 2.00 and G(feast) = 1.34 while at γ = 0.9: G(snack) = 2.00 and G(feast) = 3.87: 

Verify: 

- G₀ calculation term by term with a calculator
    - Term 1 ($k=0$): $(0.9)^0 \times R_1 = 1 \times 0 = 0$ - ✅ Verified with a calculator
    - Term 2 ($k=1$): $(0.9)^1 \times R_2 = 0.9 \times 1 = 0.9$ - ✅ Verified with a calculator
    - Term 3 ($k=2$): $(0.9)^2 \times R_3 = 0.81 \times 5 = 4.05$ - ✅ Verified with a calculator
    - Term 4 ($k=3$): $(0.9)^3 \times R_4 = 0.729 \times 0 = 0$ - ✅ Verified with a calculator
    - Term 5 ($k=4$): $(0.9)^4 \times R_5 = 0.6561 \times 10 = 6.561$ - ✅ Verified with a calculator
- γ analogy against slide 8
  - Analogy: "as patience for delayed gratification, like choosing between eating a cookie now versus baking a whole batch later"
  - ✅ since based on slide 8, as y grows, the G(feast) also grows (this is the $G_t$ at $k=0$).
- Is the slide 5 robot’s behaviour consistent with what the AI said about trial and error?
  - Yes ✅, because for each trial that the robot takes in slide 5, it kept on improving until came a time where in most of its trials, it takes the shortest route to reach the end. 

(each checkable AI answer, ✅/❌ and why)

Summary (3 bullets):

- Deep Reinforcement Learning's goal is to have an agent interact with an environment to learn the most optimized behavior possible.
- The Reinforcement Learning process is where an agent interacting with an environment in a sequential decision-making loop in which the interaction has four vital components: the state, the action, the reward, and the transition probabilities
- The Markov Decision Process (MDP) is the mathematical framework for reinforcement learning where it assumes the Markov Property that says that the future state of a system depends only on the present state and action and not on its history or past states.

Quiz question for Partner 2 (answer at the bottom of this file): Explain the Markov Property that MDP assumes.


## Station B (Partner 2)
Explore:
- B1:

| Run | Right | Up | Left | Down |
|---|---|---|---|---|
| Deterministic | 100 | 0 | 0 | 0 |
| Stochastic 0.70, run 1 | 71 | 29 | 0 | 0 |
| Stochastic 0.70, run 2 | 70 | 30 | 0 | 0 |

- B2: The arrow thickness shows the probability of each action. The closer π(Right|s₅) gets to 1.0, the thicker the Right arrow is, and at 1.0 the Up arrow disappears completely, which is the same as the deterministic policy. The closer it gets to 0, the thicker the Up arrow is, and at 0 the Right arrow disappears completely. At 0.5, the Right and Up arrows are the same thickness.
- B3: The value of the cell right next to the trophy is −1, while the value of the first cell next to the robot is −7. A value of −8 means the agent collects a total of −8 from that cell. Each step costs −1, so it takes 8 steps to reach the trophy.

Verify:
- V vs Q (AI log #1): ✅ The AI's definitions match slide 12. Vπ(s) = Eπ[Gₜ | Sₜ = s] is the expected return starting from state s, and Qπ(s,a) = Eπ[Gₜ | Sₜ = s, Aₜ = a] is the expected return after taking action a in s first. Slide 12 doesn't state outright that Q lets the agent act without a model, but it follows from these definitions together with slide 13's transition model: with Q you pick the best action directly, while with only V you need P(s'|s,a) to look ahead. The AI's grid example numbers (V(s₅) = −3 and so on) were made up and are not from the deck, so I only checked the definitions.
  
- "How many Rights?" (AI log #2): ✅ The AI said about 70, not exactly 70. My two runs at π(Right|s₅) = 0.70 gave 71 and 70 Rights. The counts changed between runs but stayed near 70, so about 70 is correct and exactly 70 is not guaranteed. The slide 11 demo samples randomly each time.
  
- Own prompt, model-based vs model-free (AI log #3): ✅ Slide 13 defines model-free RL as learning the policy or value function directly through trial and error from collected (s, a, r, s′), and model-based RL as having a transition model P(s′|s,a) and a reward model R(s,a). The slide 5 robot learns by trial and error without being given the rules, so model-free matches. The AI's list of what it would need (the two models) matches slide 13.

Summary (3 bullets):
- A policy says which action the agent takes in a state. A deterministic policy always picks the same action, while a stochastic one samples actions by probability, so counts vary between runs: at π(Right|s₅) = 0.70 I got 71 and 70 Rights, close to 70 but not exact.
  
- Vπ(s) is the expected return from a state following the policy, and Qπ(s,a) is the expected return after taking action a first. In the maze every step costs −1, so values show the steps to the trophy (−1 next to it, −7 at the start, −8 means 8 steps).
  
- A model-based agent has or learns a transition model P(s′|s,a) and a reward model R(s,a), while a model-free agent learns its policy or values directly from trial-and-error experience (s, a, r, s′), like the slide 5 robot.

Quiz question for Partner 1 (answer at the bottom of this file): On slide 13, what two models does a model-based agent have that a model-free agent does not?

## Station C (Partner 1)
Explore:
- C1 - When the agent was on $s_8$ and tried right 100 times, 85 went as intended. When the agent was on $s_3$ and tried right 100 times, the average reward was -0.88. The average reward is negative because the agent bumped to the edge on the right 88 times, which rewards -88 points. By averagin of 100 tries $-88/100= -0.88$.
- C2 - Right = 9.00, Up = 0.50 , Left = 0.50, Down = -0.57
- C3
  - Convergence run with γ = 0.9, slip 10%:
    - V(s₁) = 6.96
    - V(s₅) = 8.68
    - V(s₈) = 9.78
  - Convergence run with γ = 0.9, slip 10%, s₆ is a cliff:
    -  V(s₃) = 4.67, Arrow: $\leftarrow$

Verify: 

- All four Q values against C2 numbers:

| AI | C2 | ✅/❌ | Why |
|---|---|---|---|
| $Q(s_8, \text{Right}) = \mathbf{9.0}$ | Right = 9.00 | ✅ | Same as recorded value |
| $Q(s_8, \text{Up}) = \mathbf{0.5}$ | Up = 0.50 | ✅ | Same as recorded value |
| $Q(s_8, \text{Left}) = \mathbf{0.5}$ | Left = 0.50 | ✅ | Same as recorded value |
| $Q(s_8, \text{Down}) = \mathbf{-0.5667} \;\left(-\frac{17}{30}\right)$| Down = -0.57 | ✅ | Same as recorded value |

- S19 Cliff AI Answer cheks:
  - Answer: "Once $s_6$ becomes a cliff ($r = -10$, terminal), choosing Down from $s_3$ becomes disastrous, while Left becomes the safe optimal route. Therefore, Left maximizes expected return by moving onto the safe detour toward $s_9$ while keeping the probability of falling off the cliff as low as possible."
  - Verification: Yes ✅, the AI correctly predicted as can be seen when the same configurations towards convergence is run, $Q(s_3,\text{Down}) is negative.$

(each checkable AI answer, ✅/❌ and why)

Summary (3 bullets):
- The agent calculates the value (V) of every state where $V(s) = \max_{a} \sum_{s'} P(s' \mid s, a) \left[ R + \gamma V(s') \right]$ also called the Bellman equation.
- The $\text{Expected Value} = \sum_{s'} P(s' \mid s, a) \times \left[ R + \gamma V(s') \right]$
- To find $Q(s_8, a)$ in the Grid World from the deck, use the Bellman action-value equation: $Q(s, a) = \sum_{s', r} P(s', r \mid s, a)\,\big[\,r + \gamma V(s')\,\big]$, $Q(s_8, \text{Right}) = \mathbf{9.0}$. The answers are: $Q(s_8, \text{Up}) = \mathbf{0.5}$, $Q(s_8, \text{Left}) = \mathbf{0.5}$, $Q(s_8, \text{Down}) = \mathbf{-0.5667} \;\left(-\frac{17}{30}\right)$

Quiz question for Partner 2 (answer at the bottom of this file):

What would $V(s_1)$ be if $Q(s_1,a)$ values are:
- $Q(s_1, \text{Right}) = \mathbf{11.2}$
- $Q(s_1, \text{Up}) = \mathbf{13.5}$
- $Q(s_1, \text{Left}) = \mathbf{-0.5}$
- $Q(s_1, \text{Down}) = \mathbf{-3.59}$
## Station D (Partner 2)
Explore:

- D1: Greedy policy: s₁ → Left, s₂ → Right, s₃ → tie (either action), s₄ → Left. The tie is s₃, where Q(s₃, Left) = Q(s₃, Right) = 0.0.
- D2: The slider can't be set to exactly 100, so I used the closest setting, 101 × 101. That gives 10,201 states × 4 actions = 40,804 Q-values (about 159.4 KB). At 84 × 84 grey pixels (256 levels), the number of possible states is 256^7056 ≈ 10^16,992, which is more than the roughly 10^80 atoms in the observable universe.
- D3: The value network (critic) outputs a single number, V(s), which is 7.3 in the demo. The policy network (actor) outputs a probability for each action, π(a|s): Left 0.1, Right 0.7, Jump 0.2.
- D4: With Actor-Critic highlighted, PPO, DDPG and SAC light up. DQN (value-based) and REINFORCE (policy-based) are dimmed.

Verify:

- 84×84 images (AI log #4): ✅ The AI said 256^7056 ≈ 10^16,992 (7,056 pixels, 256 values each, 7,056 × log₁₀256 ≈ 16,992.5). Slide 23 shows the same exponent, ≈ 10^16,992. I rechecked 84 × 84 = 7,056 and 8 × log₁₀2 × 7,056 with a calculator.

- DQN, replay and REINFORCE explanations (AI log #5): (1) ✅ Slide 26 says value-based methods are restricted to discrete action spaces and use a Q-Network that outputs a Q-value for every discrete action, which matches the AI. (2) ✅ for the claim that experience replay and target networks stabilize training, which matches the DQN row on slide 27. ❓ for the details of how each works (random sampling of stored transitions, a slowly updated copy of the network), because the slides do not explain the mechanisms. (3) ✅ Slide 26 gives very high variance in gradient estimates as the Policy-Based disadvantage, and slide 27 says REINFORCE updates the policy from the full episodic return Gₜ, which matches the AI.

- Robot arm choice (AI log #6): ✅ The AI recommended DDPG, or SAC as an alternative. Slide 27's use case for DDPG is continuous control tasks like operating a robotic arm, and SAC is listed as state-of-the-art for continuous robotics, so both match. The AI also ruled out DQN because it is limited to discrete actions, which matches slide 26.

Summary (3 bullets):

- A Q-table stores one value for every state–action pair. That works for a small grid (40,804 Q-values for 101 × 101) but not for pixel inputs (about 10^16,992 states), so deep RL replaces the table with neural networks.

- The actor (policy network) outputs a probability for each action, and the critic (value network) outputs one number V(s) that evaluates the state. Actor-critic algorithms (PPO, DDPG, SAC) use both.

- Value-based methods like DQN are limited to discrete actions, policy-based methods like REINFORCE have very high variance, and actor-critic methods combine low variance with continuous actions.

Quiz question for Partner 1 (answer at the bottom of this file): On slide 27, which algorithms are classified as Actor-Critic?

## Teach-backs
| Station | Claim | Slide | ✅/❌ | Initials | Quiz Answer Right? |
|---|---|---|---|---|---|
| A | MDP assumes the Markov Property | 7 | ✅ | BF | ✅ The Markov property says the next state depends only on the current state and action, not on the entire history of past states and actions. For example, chess is Markov because the current position of the pieces is all you need to choose your next move. |
| B | A model-free agent learns the policy or value function directly through trial and error from (s, a, r, s′)| 13 | ✅ | LJ | ✅ Transition model and reward model | 
| C | The agent will choose the highest weight average of the immediate reward plus the future value | 17 | ✅ | BF | ✅ V(s₁) = 13.5. The value of a state is the Q-value of its best action, and Up has the highest Q (13.5).
| D | The critic outputs a single number V(s), and the actor outputs a probability for each action | 24 | ✅ | LJ | ✅ PPO, DDPG, and SAC |

## Catch the AI

| Your prompt	| What the AI said |	Why it’s wrong (slide + numbers) |
|---|---|---|
| In the same Grid World, how many sweeps until convergence happens whey γ = 0.9 and slip 10% ? | Because a $10\%$ slip probability creates loops where the agent can bounce back and forth between squares indefinitely (with rewards decaying by $\gamma = 0.9$ per step), exact mathematical convergence takes infinitely many sweeps ($k \to \infty$). | Slide #19 - "After 15 sweeps: largest change in V was 0.0001 → converged." |

## Exit ticket (each partner alone, no AI)
Partner 1:

- E1 - The four things in the agent-environment loop are: State, Action, Reward, and Trasition Probabilities. The only learning signal of the agent is the Reward.
- E2 - With γ = 0.9, +10 three steps from now would be worth less than +8 right now since $10  \times 0.9^3 = 7.29 < 8$
- E3 - Because going to the cliff would reward -10 to the agent which is not worth it.
- E4 - Because the number of states is way too high, hence why a DQN algorithm replaces it.
  
Partner 2:

- E1: State, Action, Reward, and Transition Probabilities. The agent's only learning signal is the reward.
- E2: It would be less than +8 since $10  \times 0.9^3 = 7.29 < 8$
- E3: Going to the cliff would reward -10 to the agent, so the agent avoided that path.
- E4: Because there are way too many states. A DQN algorithm replaces it.

## Quiz answers
- Quiz question for Partner 1 (answer at the bottom of this file): On slide 13, what two models does a model-based agent have that a model-free agent does not?
  - Transition model and reward model
- Quiz question for Partner 1 (answer at the bottom of this file): On slide 27, which algorithms are classified as Actor-Critic?
  - PPO, DDPG, and SACz
- Quiz question for Partner 2 (answer at the bottom of this file): Explain the Markov Property that MDP assumes.
    - The Markov property says the next state depends only on the current state and action, not on the entire history of past states and actions. For example, chess is Markov because the current position of the pieces is all you need to choose your next move.
- Quiz question for Partner 2 (answer at the bottom of this file): What would $V(s_1)$ be if $Q(s_1,a)$ values are:
- $Q(s_1, \text{Right}) = \mathbf{11.2}$
- $Q(s_1, \text{Up}) = \mathbf{13.5}$
- $Q(s_1, \text{Left}) = \mathbf{-0.5}$
- $Q(s_1, \text{Down}) = \mathbf{-3.59}$
    - V(s₁) = 13.5. The value of a state is the Q-value of its best action, and Up has the highest Q (13.5).