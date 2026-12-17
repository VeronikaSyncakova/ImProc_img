"""Agents for Fishing Trip (MALIS, Project 2).

This file is a skeleton. Write all your agents in it.

Do NOT modify the class LearningAgent nor the function sail(): they define how
every learning agent interacts with the simulator, and they are used to run
your agents during grading.

Planning (Part II)
------------------
A planner reads the model of the bay (bay.states(), bay.model(), see trip.py)
and computes the best action for every state. It does not sail.

    planner = BestPlan()
    planner.solve(bay)
    value, cells = bay.evaluate(planner.act)
    bay.show(cells)

Learning (Parts III and IV)
---------------------------
A learning agent only sails. For every day, sail(agent, bay) calls:

    action = agent.choose(state)                      at the first hour
    agent.update(state, action, reward, next_state, next_action, done)
                                                      after every hour

next_action is the action the agent has already chosen for the next hour, with
choose(next_state). It is None at the end of the day.

When done is True, the day is over: next_state is the end of the day (hour 12,
or the wreck in the stormy bay). It has no future, so it has no value: do not
look it up in your tables (they only have hours 0 to 11). An agent only learns
through update(). It must not use bay.model() or bay.average_catch.

Example
-------
    from trip import FishingTrip
    from agents import RandomAgent, sail

    bay = FishingTrip(team=TEAM)
    agent = RandomAgent(seed=0)
    totals = sail(agent, bay, days=100)               # catch of each day
"""
import numpy as np

from trip import HOURS, N_ACTIONS, SIZE

# ---------------------------------------------------------------------------
# Provided: do not modify
# ---------------------------------------------------------------------------


class LearningAgent:
    """Base class for the agents of Parts III and IV.

    Parameters
    ----------
    gamma : float
        Discount factor (1.0: no discount).
    seed : int or None
        Seed of the agent's own random generator, self.rng. Use self.rng for
        any random decision, so that results can be reproduced.

    self.day counts the days already sailed (sail() increases it). Use it, for
    instance, to make the exploration change over the days.
    """

    def __init__(self, gamma=1.0, seed=None):
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.day = 0

    def choose(self, state):
        """Return the action for state (hour, x, y), an int between 0 and 4."""
        raise NotImplementedError

    def update(self, state, action, reward, next_state, next_action, done):
        """Called after every hour with what happened."""

    def greedy(self, state):
        """Best action for state according to what the agent learned, without
        exploration. Used to draw the learned route with bay.evaluate(agent.greedy)."""
        raise NotImplementedError


def sail(agent, bay, days):
    """Sail days days of bay with agent, which keeps learning from one day to the next.

    Returns a numpy array with the catch of each day (kg).
    """
    totals = np.zeros(days)
    for d in range(days):
        state = bay.reset()
        action = int(agent.choose(state))
        done = False
        while not done:
            next_state, reward, done = bay.step(action)
            next_action = None if done else int(agent.choose(next_state))
            agent.update(state, action, reward, next_state, next_action, done)
            state, action = next_state, next_action
        totals[d] = bay.total
        agent.day += 1
    return totals


# ---------------------------------------------------------------------------
# Provided example agent (baseline)
# ---------------------------------------------------------------------------


class RandomAgent(LearningAgent):
    """Chooses an action uniformly at random every hour. Learns nothing."""

    def choose(self, state):
        return int(self.rng.integers(N_ACTIONS))

    def greedy(self, state):
        return 4


# ---------------------------------------------------------------------------
# Your planner (Part II)
# ---------------------------------------------------------------------------


class BestPlan:
    """Task 5: the best plan, computed backwards from the last hour of the day.

    solve(bay) fills self.value and self.policy, two numpy arrays of shape
    (HOURS, SIZE, SIZE): for every state (hour, x, y), the best expected catch
    from that state to the end of the day, and the action that achieves it.

    bay.model(state, action) returns (next_state, reward, done). When done is
    True, the day is over after this action: nothing more can be caught, and
    next_state (hour 12) is not in the arrays.
    """

    def __init__(self):
        self.value = np.zeros((HOURS, SIZE, SIZE))
        self.policy = np.zeros((HOURS, SIZE, SIZE), dtype=int)

    def solve(self, bay):
        """Backward induction: fill self.value and self.policy, from hour 11 down to 0."""
        # go through the states from the last hour to the first
        for t in range(HOURS - 1, -1, -1):
            for x in range(SIZE):
                for y in range(SIZE):
                    best_value = -np.inf
                    best_action = 0
                    for a in range(N_ACTIONS):
                        next_state, reward, done = bay.model((t, x, y), a)
                        if done:
                            future = 0.0              # day over: nothing more to gain
                        else:
                            nt, nx, ny = next_state
                            future = self.value[nt, nx, ny]   # already computed (hour t+1)
                        q = reward + future           # Bellman optimality equation
                        if q > best_value:
                            best_value = q
                            best_action = a

                    self.value[t, x, y] = best_value
                    self.policy[t, x, y] = best_action

    def act(self, state):
        """Best action for state (hour, x, y)."""
        t, x, y = state
        return int(self.policy[t, x, y])


# ---------------------------------------------------------------------------
# Your learning agents (Parts III and IV)
# ---------------------------------------------------------------------------


class QLearningAgent(LearningAgent):
    """Task 8: Q-learning.

    Note: np.argmax returns the first of several equal values. When actions
    are tied (for instance, a table full of zeros), it always picks action 0.

    Note: without discount (gamma = 1), Q(state, action) estimates the catch
    from that state until night, not the catch of a single hour.

    Q[t, x, y, a] stores the estimated discounted future net catch in kg
    after taking action a at state (t, x, y) and acting greedily thereafter.
    alpha is the learning rate, epsilon the probability of random exploration,
    initial_value the initial estimate of every state-action pair, and gamma
    the discount factor. seed controls random exploration and tie-breaking.
    No model, map, or mean catches are accessed during learning.
    """

    def __init__(self, alpha=0.1, epsilon=0.1, initial_value=0.0,
                    gamma=1.0, seed=None):
            super().__init__(gamma=gamma, seed=seed)
            if not 0 < alpha <= 1:
                raise ValueError("alpha must be in (0, 1]")
            if not 0 <= epsilon <= 1 or not 0 <= gamma <= 1:
                raise ValueError("epsilon and gamma must be in [0, 1]")
            self.alpha = float(alpha)
            self.epsilon = float(epsilon)
            self.initial_value = float(initial_value)
            self.Q = np.full((HOURS, SIZE, SIZE, N_ACTIONS),
                            self.initial_value, dtype=float)

    def choose(self, state):
        """Epsilon-greedy behavior; break greedy ties uniformly at random."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        values = self.Q[state]
        tied = np.flatnonzero(values == values.max())
        return int(tied[0] if len(tied) == 1 else self.rng.choice(tied))

    def update(self, state, action, reward, next_state, next_action, done):
        """One Q-learning update; the sampled next action is not the target."""
        index = (*state, action)
        future = 0.0 if done else self.Q[next_state].max()
        target = reward + self.gamma * future
        self.Q[index] += self.alpha * (target - self.Q[index])

    def greedy(self, state):
        """Deterministic greedy policy for reproducible route evaluation."""
        return int(self.Q[state].argmax())


# Tasks 11 and 12 (optional): add your SARSA agent below, as a subclass of LearningAgent
# (or of your QLearningAgent, if you want to reuse its code).

class ScheduledQLearningAgent(QLearningAgent):
    """Q-learning with an optional decreasing exploration probability.

    decay_days=None preserves the original, fixed-epsilon behavior.
    Otherwise epsilon on day d is epsilon / (1 + d / decay_days).
    The original QLearningAgent update is inherited unchanged.
    """

    def __init__(self, alpha=0.1, epsilon=0.1, initial_value=0.0,
                 gamma=1.0, seed=None, decay_days=None):
        super().__init__(alpha=alpha, epsilon=epsilon,
                         initial_value=initial_value, gamma=gamma, seed=seed)
        if decay_days is not None and decay_days <= 0:
            raise ValueError("decay_days must be positive or None")
        self.decay_days = decay_days

    def choose(self, state):
        if self.decay_days is None:
            return super().choose(state)
        epsilon_today = self.epsilon / (1 + self.day / self.decay_days)
        if self.rng.random() < epsilon_today:
            return int(self.rng.integers(N_ACTIONS))
        values = self.Q[state]
        tied = np.flatnonzero(values == values.max())
        return int(tied[0] if len(tied) == 1 else self.rng.choice(tied))


class SARSAAgent(ScheduledQLearningAgent):
    """SARSA: on-policy TD control with fixed or decreasing epsilon.

    Reuses action selection, initialization and the Q table. The sole update
    difference is using the value of the next action that was actually chosen.
    """

    def update(self, state, action, reward, next_state, next_action, done):
        index = (*state, action)
        future = 0.0 if done else self.Q[(*next_state, next_action)]
        target = reward + self.gamma * future
        self.Q[index] += self.alpha * (target - self.Q[index])