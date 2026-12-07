"""Thinking ahead: before each move, try each of the four things, play each one forward with the pilot
flying, and do the one that ended best. Played all the way down, it's never worse than the pilot alone
(the pilot's own move is one of the four), and it can save a landing the pilot would have lost. Slower:
it flies 4 futures for every step. The four futures go to Hyperion as one batch: 4 rows per lander.
"""
import numpy as np


def plan_act(pilot, eng, env, ahead=60):
    """The best move for every copy in env (any skill), by trying each move and flying `ahead` steps into the
    future with the pilot. The world is copied whole (its own dice too), so the futures are what would happen."""
    import copy
    A = pilot.sizes[-1]
    value = np.full((env.n, A), -np.inf)
    for a in range(A):
        future = copy.deepcopy(env)
        future.step(np.full(env.n, a))
        for _ in range(ahead):
            if future.done.all():
                break
            future.step(pilot.act(eng, future.observe()))
        value[:, a] = future.result() - (0.04 * future.fuel if hasattr(future, 'fuel') and np.ndim(future.fuel) else 0)
    return np.argmax(value, 1)
