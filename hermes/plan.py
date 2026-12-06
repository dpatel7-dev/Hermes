"""Thinking ahead: before each move, try each of the four things, play each one forward with the pilot
flying, and do the one that ended best. Played all the way down, it's never worse than the pilot alone
(the pilot's own move is one of the four), and it can save a landing the pilot would have lost. Slower:
it flies 4 futures for every step. The four futures go to Hyperion as one batch: 4 rows per lander.
"""
import numpy as np


def plan_act(pilot, eng, env, ahead=60):
    """The best of the 4 moves for every lander in env, by flying each one `ahead` steps into the future."""
    n = env.n
    future = env.copy()
    # 4 copies of every lander: row i*4 + a tries move a first
    for k in ('s', 'done', 'fuel', 'score', 'landed'):
        setattr(future, k, np.repeat(getattr(env, k), 4, axis=0))
    future.gusts = np.repeat(env.gusts, 4, axis=1)
    future.n = n * 4
    future.step(np.tile(np.arange(4), n))
    for _ in range(ahead):
        if future.done.all():
            break
        future.step(pilot.act(eng, future.observe()))
    # how it went: the score each future got (a landing's 100, or a crash), and for any still flying, what
    # they've lost so far for falling too fast, drifting and leaning (the lander takes a little off for those every step)
    value = future.score - 0.04 * future.fuel
    return np.argmax(value.reshape(n, 4), 1)
