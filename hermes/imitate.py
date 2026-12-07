"""Copy the ordinary rule first, so learning starts from a pilot that's already as good as it.

A new pilot does random things, and in a world like the robot's (cross a room without touching anyone),
random pilots almost never reach the goal, so evolution has nothing to go on. So before evolution, Hermes
watches the ordinary rule and learns to do what it does: ordinary supervised learning (backpropagation, in
floats, on this computer or RunPod; the base is trained elsewhere, like every model here). Then evolution, on
Hyperion, only has to find where it can do better than the rule.

It watches the rule, then flies itself while the rule says what it would have done (so it also learns what
to do in places only its own mistakes take it: "DAgger").
"""
import numpy as np

from .skills import SKILLS, make


def _forward(ws, x):
    hs = [x]
    for i, w in enumerate(ws):
        x = x @ w
        if i < len(ws) - 1:
            x = np.maximum(x, 0)
        hs.append(x)
    return hs


def gather(skill, pilot_ws, worlds=128, seed=0, wind=0.0, mix=0.0, noise=0.1):
    """(what was seen, what the rule would do) along the way, flying the rule (mix=0) or the pilot (mix=1);
    with a little randomness either way, so it sees what happens after a slip."""
    env = make(skill, worlds, seed, wind)
    rule = SKILLS[skill].rule
    r = np.random.default_rng(seed + 1)
    nA = len(SKILLS[skill].ACTIONS)
    X, Y = [], []
    while not env.done.all():
        obs = env.observe()
        want = np.asarray(rule(obs, env)).astype(int)
        live = ~env.done
        X.append(obs[live])
        Y.append(want[live])
        act = want
        if mix > 0:
            mine = np.argmax(_forward(pilot_ws, obs)[-1], 1)
            act = np.where(r.random(worlds) < mix, mine, want)
        act = np.where(r.random(worlds) < noise, r.integers(0, nA, worlds), act)
        env.step(act)
    return np.concatenate(X), np.concatenate(Y)


def fit(ws, X, Y, steps=1500, batch=256, lr=3e-3, seed=0):
    """Teach the network to pick Y from X (cross-entropy, Adam). Returns how often it now agrees."""
    r = np.random.default_rng(seed)
    ws = [w.astype(np.float64) for w in ws]
    m = [np.zeros_like(w) for w in ws]
    v = [np.zeros_like(w) for w in ws]
    for t in range(1, steps + 1):
        i = r.integers(0, len(X), batch)
        x, y = X[i].astype(np.float64), Y[i]
        hs = _forward(ws, x)
        s = hs[-1]
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        p[np.arange(batch), y] -= 1
        d = p / batch
        for k in range(len(ws) - 1, -1, -1):
            g = hs[k].T @ d
            if k:
                d = (d @ ws[k].T) * (hs[k] > 0)
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g * g
            ws[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    agree = float((np.argmax(_forward(ws, X.astype(np.float64))[-1], 1) == Y).mean())
    return [w.astype(np.float32) for w in ws], agree


def soften(pilot, X, target=0.8):
    """Scale the last layer down (which never changes which move it picks) until, on average, the move it picks
    has about `target` of the probability: so while it learns, the crowd still tries other moves sometimes."""
    lo, hi = 1e-3, 1.0
    last = pilot.w[-1].copy()
    for _ in range(30):
        c = (lo + hi) / 2
        s = _forward(pilot.w[:-1] + [last * c], X.astype(np.float64))[-1]
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        if p.max(1).mean() > target:
            hi = c
        else:
            lo = c
    pilot.w[-1] = (last * min(1.0, hi)).astype(np.float32)


def imitate(pilot, skill, rounds=3, worlds=128, steps=1500, seed=0, wind=0.0, log=print, target=0.8):
    """Make pilot copy the skill's ordinary rule. Returns how often it agrees with the rule on what it saw."""
    X, Y = gather(skill, pilot.w, worlds, seed, wind, mix=0.0)
    agree = 0.0
    for k in range(rounds):
        pilot.w, agree = fit(pilot.w, X, Y, steps, seed=seed + k)
        if log:
            log('copying the ordinary rule, round %d: agrees on %.1f%% of %d moves' % (k + 1, 100 * agree, len(Y)))
        if k + 1 < rounds:
            x2, y2 = gather(skill, pilot.w, worlds, seed + 101 * (k + 1), wind, mix=1.0, noise=0.05)
            X, Y = np.concatenate([X, x2]), np.concatenate([Y, y2])
    if target:
        soften(pilot, X, target)
    return agree
