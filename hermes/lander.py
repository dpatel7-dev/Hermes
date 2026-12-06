"""The lander: a little spaceship coming down onto a landing pad, in 2D, many at once.

It has a main engine (pushes it along the way it's pointing) and two side jets (turn it left or right).
Each step, its pilot picks one of four things: 0 nothing, 1 main engine, 2 turn left, 3 turn right.

    x, y        where it is (the pad is at x = 0, the ground at y = 0)
    vx, vy      how fast it's going
    angle, spin which way it's pointing (0 is straight up), and how fast that's changing

A landing counts when it touches down on the pad, slowly, upright. Everything here is plain numpy, for a
whole batch of landers at once (one row each), so the pilot's multiplies can be one matrix for all of them.
"""
import numpy as np

DT = 0.05
GRAVITY = 1.6            # like the Moon's
THRUST = 3.2             # the main engine
TURN = 3.0               # the side jets
PAD = 0.25               # half the pad's width
STEPS = 320              # 16 seconds, at most
SAFE_SPEED, SAFE_SIDE, SAFE_ANGLE = 0.6, 0.35, 0.3
ACTIONS = ('nothing', 'main engine', 'turn left', 'turn right')
OBS = 9                  # what the pilot sees (the last one is always 1: the pilot's "bias")


class Landers:
    def __init__(self, n, seed=0, wind=0.0):
        self.rng = np.random.default_rng(seed)
        self.n, self.wind = n, wind
        r = self.rng
        self.s = np.stack([r.uniform(-1.2, 1.2, n), r.uniform(1.6, 2.2, n), r.uniform(-0.4, 0.4, n), r.uniform(-0.3, 0.0, n),
                           r.uniform(-0.25, 0.25, n), r.uniform(-0.2, 0.2, n)], 1).astype(np.float64)
        self.t = 0
        self.done = np.zeros(n, bool)
        self.fuel = np.zeros(n)
        self.score = np.zeros(n)
        self.landed = np.zeros(n, bool)
        self.gusts = r.normal(0, 1, (STEPS, n)) * wind

    def copy(self):
        c = Landers.__new__(Landers)
        c.__dict__ = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}
        c.rng = np.random.default_rng(self.rng.integers(1 << 62))
        return c

    def observe(self):
        x, y, vx, vy, a, w = self.s.T
        return np.stack([x / 1.5, y / 2 - 0.5, vx, vy, np.sin(a), np.cos(a) - 0.5, w / 2, (y < 0.4) * 1.0, np.ones(self.n)], 1).astype(np.float32)

    def step(self, act):
        """Every lander that's still flying does what it's told; the ones that are down stay down."""
        act = np.asarray(act)
        live = ~self.done
        x, y, vx, vy, a, w = self.s.T.copy()
        main = (act == 1) & live
        w = w + DT * TURN * ((act == 2) * 1.0 - (act == 3) * 1.0) * live
        w *= 0.98
        a = a + DT * w * live
        vx = vx + DT * (-np.sin(a) * THRUST * main + self.gusts[min(self.t, STEPS - 1)] * live)
        vy = vy + DT * (np.cos(a) * THRUST * main - GRAVITY) * live
        x = x + DT * vx * live
        y = y + DT * vy * live
        self.fuel += main + 0.3 * ((act >= 2) & live)
        # a little every step, so there's something to learn from before the first good landing: coming
        # down faster than is safe for the height, going up, drifting from the pad, leaning over
        safe = 0.3 + 0.6 * np.maximum(y, 0)
        self.score -= live * (0.6 * np.maximum(-vy - safe, 0) + 0.3 * np.maximum(vy, 0) + 0.08 * np.minimum(np.abs(x), 2)
                              + 0.1 * np.minimum(np.abs(_wrap(a)), 1.5))
        self.s = np.where(live[:, None], np.stack([x, y, vx, vy, a, w], 1), self.s)
        self.t += 1
        down = live & (y <= 0)
        lost = live & ((np.abs(x) > 2.5) | (y > 3.5))
        out_of_time = live & (self.t >= STEPS)
        if down.any():
            speed = np.hypot(vx, vy)
            ok = (np.abs(vy) < SAFE_SPEED) & (np.abs(vx) < SAFE_SIDE) & (np.abs(_wrap(a)) < SAFE_ANGLE) & (np.abs(x) < PAD)
            self.landed |= down & ok
            self.score += down * (np.where(ok, 100.0, -20.0 * np.minimum(speed, 5)) - 20 * np.minimum(np.abs(x), 2) - 10 * np.minimum(np.abs(_wrap(a)), 1.5))
        self.score += (lost | out_of_time) * (-60.0 - 20 * np.minimum(np.hypot(x, y), 3))
        self.done |= down | lost | out_of_time
        return self.done

    def result(self):
        """Each lander's score: 100 for a good landing, less for hard, off the pad or tipped over; minus fuel."""
        return self.score - 0.04 * self.fuel


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def fly(pilot, n=32, seed=0, wind=0.0, keep=False):
    """Fly n landers with pilot(observations) -> actions until they're all down. Returns the landers
    (and, with keep=True, every state along the way, for drawing)."""
    env = Landers(n, seed, wind)
    path = [env.s.copy()] if keep else None
    while not env.done.all():
        env.step(pilot(env.observe(), env))
        if keep:
            path.append(env.s.copy())
    return (env, np.stack(path)) if keep else env
