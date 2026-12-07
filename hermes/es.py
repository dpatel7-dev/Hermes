"""Evolution strategies: how Hermes learns every skill, with only forward passes (so only multiplies Hyperion does).

Each generation: make a crowd of pilots, each one the current pilot nudged at random (in pairs: one
nudged one way, its twin the opposite way), fly every one of them on the same landers, and move the
current pilot towards the nudges that scored best. No backpropagation, no gradients through the network:
every number that needs a chip is a pilot looking at landers, which is one matrix multiply per layer for
a whole batch of landers.
"""
import numpy as np

from .skills import make


def ranks(x):
    """Scores as evenly spaced numbers from -0.5 to 0.5 by their order (so one lucky landing can't take
    over); equal scores get equal ranks (so a crowd that all did the same teaches nothing, rightly)."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind='stable')
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):
        same = x == v
        r[same] = r[same].mean()
    return r / max(1, len(x) - 1) - 0.5


def evaluate(pilot, eng, flat, landers=16, seed=0, wind=0.0, explore=True, skill='lander'):
    """Mean score of the pilot with these weights, over a batch of landers. explore: moves picked at random
    in proportion to how good they look (the same random numbers for every pilot in a generation, so the
    only difference between them is their weights)."""
    weights = _weights(pilot, flat)
    env = make(skill, landers, seed, wind)
    dice = np.random.default_rng(seed + 7) if explore else None
    while not env.done.all():
        env.step(pilot.act(eng, env.observe(), weights, dice))
    rep = env.report()
    return float(env.result().mean()), float(env.landed.mean()) if hasattr(env, 'landed') else float(list(rep.values())[0])


def _weights(pilot, flat):
    out, at = [], 0
    for w in pilot.w:
        out.append(flat[at:at + w.size].reshape(w.shape).astype(np.float32))
        at += w.size
    return out


class ES:
    def __init__(self, pilot, pairs=16, sigma=0.06, lr=0.03, seed=0, skill='lander'):
        self.pilot, self.pairs, self.sigma, self.lr, self.skill = pilot, pairs, sigma, lr, skill
        self.rng = np.random.default_rng(seed)
        self.theta = pilot.flat().astype(np.float64)
        self.m = np.zeros_like(self.theta)
        self.v = np.zeros_like(self.theta)
        self.t = 0

    def generation(self, eng, landers=16, seed=0, wind=0.0):
        """One step of learning. Returns the crowd's mean score and how many of the crowd's landers landed."""
        eps = self.rng.standard_normal((self.pairs, self.theta.size))
        scores, landed = [], []
        for e in eps:
            for sign in (1, -1):
                s, l = evaluate(self.pilot, eng, self.theta + sign * self.sigma * e, landers, seed, wind, skill=self.skill)
                scores.append(s)
                landed.append(l)
        r = ranks(np.array(scores)).reshape(self.pairs, 2)
        grad = ((r[:, 0] - r[:, 1])[:, None] * eps).sum(0) / (self.pairs * self.sigma)
        grad -= 0.005 * self.theta                         # a little pull towards small weights
        self.t += 1                                        # Adam, going up the hill
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad * grad
        self.theta += self.lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)
        self.pilot.set_flat(self.theta)
        return float(np.mean(scores)), float(np.mean(landed))

    def state(self):
        return {'theta': self.theta, 'm': self.m, 'v': self.v, 't': self.t}

    def load_state(self, z):
        self.theta, self.m, self.v, self.t = z['theta'], z['m'], z['v'], int(z['t'])
        self.pilot.set_flat(self.theta)
