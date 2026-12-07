"""Hermes's pilot: a small network that looks at the lander and picks what to do, quickly.

    what it sees (9) -> 32 -> 32 -> a score for each of the 4 things it can do; it does the best one

Three matrix multiplies, with ReLU between them, and no other maths: so the whole pilot can run on Hyperion
by itself, in int8, with Hyperion's own ReLU and rounding between the layers (see export() and chip_act()).
The last thing it sees is always 1, which gives the first layer its bias.
"""
import json

import numpy as np

from .lander import OBS

SIZES = (OBS, 32, 32, 4)


class Pilot:
    def __init__(self, sizes=SIZES, seed=0):
        r = np.random.default_rng(seed)
        self.sizes = tuple(sizes)
        self.w = [(r.normal(0, np.sqrt(2.0 / a), (a, b)) * (0.5 if i == len(sizes) - 2 else 1.0)).astype(np.float32)
                  for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:]))]

    # ── the weights as one long row (what evolution strategies nudges) ──
    def flat(self):
        return np.concatenate([w.ravel() for w in self.w])

    def set_flat(self, v):
        out, at = [], 0
        for w in self.w:
            out.append(v[at:at + w.size].reshape(w.shape).astype(np.float32))
            at += w.size
        self.w = out
        return self

    def scores(self, eng, obs, weights=None):
        """obs (landers x 9) -> scores (landers x 4), every multiply through the engine."""
        h = obs
        ws = weights or self.w
        for i, w in enumerate(ws):
            h = eng.mm(h, w)
            if i < len(ws) - 1:
                h = np.maximum(h, 0)
        return h

    def act(self, eng, obs, weights=None, rng=None):
        """The best move for each lander; with rng, a move picked at random in proportion to how good it
        looks (softmax), which is how it tries things out while it learns."""
        s = self.scores(eng, obs, weights)
        if rng is None:
            return np.argmax(s, 1)
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        return (p.cumsum(1) < rng.random((len(s), 1))).sum(1).clip(0, s.shape[1] - 1)

    # ── keeping it ──
    def save(self, path, extra=None):
        np.savez(path, __sizes__=np.array(self.sizes), __extra__=json.dumps(extra or {}), **{'w%d' % i: w for i, w in enumerate(self.w)})

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        p = cls(tuple(int(s) for s in z['__sizes__']))
        p.w = [z['w%d' % i].astype(np.float32) for i in range(len(p.sizes) - 1)]
        return p, json.loads(str(z['__extra__']))


# ── all in int8, on Hyperion by itself ──────────────────────────────────────────────────────────────

def export(pilot, eng, seed=99, n=256, skill='lander'):
    """The pilot as whole numbers for Hyperion: int8 weights, how to turn what it sees into int8, and the
    shift after each layer (Hyperion's READ does ReLU, then rounds and shifts back into int8). The sizes
    of things are measured by flying n landers with the ordinary pilot first."""
    from .skills import run
    seen = []

    def watch(obs, env):
        seen.append(obs)
        return pilot.act(eng, obs)
    run(skill, watch, n=n, seed=seed)
    obs = np.concatenate(seen)
    big = np.maximum(np.percentile(np.abs(obs), 99.9, axis=0), 1e-3)
    in_scale = big / 127.0                                   # what one step of int8 is worth, for each thing it sees
    q = np.clip(np.rint(obs / in_scale), -127, 127).astype(np.int64)
    layers, h = [], q
    for i, w in enumerate(pilot.w):
        wf = w * in_scale[:, None] if i == 0 else w          # the inputs' scales go into the first weights
        ws = max(float(np.abs(wf).max()) / 127.0, 1e-12)
        w8 = np.clip(np.rint(wf / ws), -127, 127).astype(np.int8)
        acc = h @ w8.astype(np.int64)
        last = i == len(pilot.w) - 1
        if last:
            layers.append({'w': w8.tolist(), 'shift': None})
            break
        top = float(np.percentile(np.maximum(acc, 0), 99.9)) or 1.0
        shift = max(0, int(np.ceil(np.log2(top / 127.0)))) if top > 127 else 0
        layers.append({'w': w8.tolist(), 'shift': shift})
        h = np.clip((np.maximum(acc, 0) + ((1 << (shift - 1)) if shift else 0)) >> shift, -128, 127)
    return {'in_scale': in_scale.tolist(), 'layers': layers, 'sizes': list(pilot.sizes)}


def chip_act(eng, chip, obs):
    """Pick actions with only Hyperion's int8 maths: the multiplies, the ReLU and the rounding all on the chip."""
    q = np.clip(np.rint(np.asarray(obs) / np.array(chip['in_scale'])), -127, 127).astype(np.int8)
    h = q
    for layer in chip['layers']:
        w8 = np.array(layer['w'], dtype=np.int8)
        if layer['shift'] is None:
            return np.argmax(eng.mm_int(h, w8), 1)
        h = eng.mm_int(h, w8, relu=True, shift=layer['shift'])
    return np.argmax(h, 1)
