"""Hermes's real-life skills. Each is a little world, many copies at once (one row each), where Hermes makes a
quick decision every step. Every world has a safety shield: rules that always win over Hermes (it can't heat
a freezing room less, drain the backup battery, drive into a person, or drop something fragile down a chute),
and an ordinary rule to beat (what a simple controller would do).

    home      heating and cooling a home: comfortable when people are in, cheap when power is dear
    battery   a home battery with solar panels: when to charge, use, save or sell, as prices and sun change
    robot     a robot (or a drone) crossing a room full of moving people, round a table, to reach its goal
    sorting   a sorting line: read each parcel, judge it, and send it to the right place (or to a person)
    lander    a spaceship landing on a pad (Hermes's first skill)

Every world has: OBS (what Hermes sees, the last always 1), ACTIONS (what it can do), observe(), step(actions)
(the shield goes first), done, result() (each copy's score: higher is better), report() (what it means in
real life: dollars, degrees, parcels), and rule(obs, env) (the ordinary way, to compare).
"""
import numpy as np

from .lander import Landers


class World:
    NAME, OBS, ACTIONS, STEPS = '', 1, ('nothing',), 1

    def __init__(self, n, seed=0):
        self.n, self.t = n, 0
        self.rng = np.random.default_rng(seed)
        self.done = np.zeros(n, bool)
        self.score = np.zeros(n)
        self.overrides = 0

    HOURS = ()                        # settings given in hours that the world keeps in steps

    def _like(self):
        """Make every copy like yours (see set_like): a number for all of them, or [low, high] to spread them."""
        for k, v in LIKE.items():
            name, mul = (k[:-5], self.STEPS / 24) if k.endswith('_hour') and k[:-5] in self.HOURS else (k, 1)
            cur = getattr(self, name, None)
            if not isinstance(cur, np.ndarray) or cur.shape != (self.n,):
                raise SystemExit('%s: there\'s no setting called "%s" (the settings: %s)' % (
                    self.NAME, k, ', '.join(sorted(a + ('_hour' if a in self.HOURS else '') for a, x in vars(self).items()
                                                   if isinstance(x, np.ndarray) and x.shape == (self.n,) and a not in ('done', 'score')))))
            val = self.rng.uniform(v[0], v[1], self.n) if isinstance(v, (list, tuple)) else np.full(self.n, v, dtype=float)
            setattr(self, name, (val * mul).astype(cur.dtype) if cur.dtype != bool else val.astype(bool))

    def step(self, act):
        act = np.asarray(act).astype(int).copy()
        safe = self.safe(act)
        self.overrides += int(((safe != act) & ~self.done).sum())
        self._step(safe)
        self.t += 1
        if self.t >= self.STEPS:
            self.done[:] = True
        return self.done

    def result(self):
        return self.score.copy()


# ── home: heating and cooling ───────────────────────────────────────────────────────────────────────

class Home(World):
    NAME = 'home'
    OBS = 12
    HOURS = ('leave', 'back')
    ACTIONS = ('off', 'heat low', 'heat high', 'cool low', 'cool high')
    STEPS = 288                       # a day, a decision every 5 minutes
    DT = 5 / 60
    POWER = np.array([0.0, 2.0, 4.0, 2.0, 4.0])        # kW the heat pump draws
    SIGN = np.array([0, 1, 1, -1, -1])
    COP = 3.0                         # heat moved per unit of electricity
    LOW, HIGH = 20.0, 24.0            # comfortable, when someone's home

    def __init__(self, n, seed=0):
        super().__init__(n, seed)
        r = self.rng
        self.mean_out = r.uniform(-4, 30, n)            # winter to summer
        self.swing = r.uniform(3, 8, n)
        self.tau = r.uniform(8, 20, n)                  # hours for the inside to drift towards the outside (insulation)
        self.cap = r.uniform(1.5, 3.0, n)               # kWh of heat to move the inside by 1 degree
        self.leave = r.integers(84, 108, n)             # 7:00-9:00 (in 5-minute steps)
        self.back = r.integers(192, 228, n)             # 16:00-19:00
        self.home_all_day = r.random(n) < 0.25
        self.peak = r.uniform(0.28, 0.42, n)            # $/kWh, 4-9 pm (0.13 the rest of the day)
        self._like()
        self.T = self.mean_out + r.uniform(-2, 2, n) + (self.mean_out < 18) * 8 - (self.mean_out > 26) * 4
        self.cost = np.zeros(n)
        self.cold = np.zeros(n)                        # degree-hours outside the comfortable band, with someone home

    def outside(self, t=None):
        t = self.t if t is None else t
        return self.mean_out + self.swing * np.sin((t / 288.0 - 0.375) * 2 * np.pi)

    def occupied(self, t=None):
        t = self.t if t is None else t
        return self.home_all_day | (t < self.leave) | (t >= self.back)

    def price(self, t=None):
        t = self.t if t is None else t
        return np.where((t >= 192) & (t < 252), self.peak, 0.13)

    def observe(self):
        occ = self.occupied()
        nxt = np.where(occ, 0, np.where(self.t < self.back, self.back - self.t, 288 - self.t + self.leave * 0))
        ahead = np.mean([self.price(min(287, self.t + k)) for k in range(0, 24, 4)], axis=0)
        tt = self.t / 288.0 * 2 * np.pi
        return np.stack([self.T / 30, self.outside() / 30, occ * np.maximum(self.LOW - self.T, 0) / 5, occ * np.maximum(self.T - self.HIGH, 0) / 5,
                         occ * 1.0, np.minimum(nxt, 144) / 144, np.broadcast_to(self.price(), (self.n,)) / 0.4, ahead / 0.4, np.full(self.n, np.sin(tt)), np.full(self.n, np.cos(tt)),
                         (self.T - self.outside()) / 30, np.ones(self.n)], 1).astype(np.float32)

    def safe(self, act):
        occ = self.occupied()
        act = np.where(self.T < 12, 2, act)                                 # never let it freeze (pipes)
        act = np.where(self.T > 31, 4, act)                                 # or bake
        act = np.where(occ & (self.T < self.LOW - 2) & (self.SIGN[act] <= 0), 1, act)
        act = np.where(occ & (self.T > self.HIGH + 2) & (self.SIGN[act] >= 0), 3, act)
        return act

    def _step(self, act):
        live = ~self.done
        heat = self.SIGN[act] * self.POWER[act] * self.COP
        self.T = self.T + live * self.DT * (-(self.T - self.outside()) / self.tau + heat / self.cap)
        spend = self.POWER[act] * self.DT * self.price() * live
        occ = self.occupied(self.t + 1)
        off = occ * (np.maximum(self.LOW - self.T, 0) + np.maximum(self.T - self.HIGH, 0)) * self.DT * live
        self.cost += spend
        self.cold += off
        self.score -= spend + 0.6 * off                      # a degree-hour of discomfort is worth 60 cents

    def report(self):
        return {'cost $': float(self.cost.mean()), 'uncomfortable degree-hours': float(self.cold.mean())}

    @staticmethod
    def rule(obs, env):
        """An ordinary thermostat: 20-24 when home, 16-28 when away, full power."""
        occ = env.occupied()
        lo, hi = np.where(occ, 20.5, 16), np.where(occ, 23.5, 28)
        return np.where(env.T < lo, 2, np.where(env.T > hi, 4, 0))


# ── battery: a home battery and solar panels ────────────────────────────────────────────────────────

class Battery(World):
    NAME = 'battery'
    OBS = 12
    ACTIONS = ('hold', 'store the sun', 'charge from grid', 'power the house', 'sell to grid')
    STEPS = 96                        # a day, every 15 minutes
    DT = 0.25
    CAP, POWER, EFF, RESERVE = 13.5, 5.0, 0.95, 0.1   # kWh, kW, one way, kept for a power cut

    def __init__(self, n, seed=0):
        super().__init__(n, seed)
        r = self.rng
        self.soc = r.uniform(0.15, 0.9, n)
        self.peak_sun = r.uniform(3, 8, n)                      # kW the panels give at noon on a clear day
        self.cap_kwh = np.full(n, self.CAP)
        self.base = r.uniform(0.3, 0.7, n)                      # kW the house always uses
        self.evening = np.full(n, 2.2)                          # kW extra around 7 pm
        self.peak = r.uniform(0.85, 1.2, n) * 0.38              # $/kWh, 4-9 pm
        self.day = self.peak / 0.38 * 0.2                       # 7 am - 4 pm
        self.night = self.peak / 0.38 * 0.11
        self.sell = r.uniform(0.04, 0.09, n)
        self._like()
        cloud = np.clip(r.normal(0.75, 0.25, (self.STEPS + 16, n)), 0.05, 1.0)
        h = np.arange(self.STEPS + 16) * self.DT
        self.sun = np.maximum(0, np.sin((h - 6) / 12 * np.pi))[:, None] * self.peak_sun * cloud * (h[:, None] < 24)
        self.load = self.base + 1.2 * np.exp(-((h[:, None] - 7.5) ** 2) / 2) + self.evening * np.exp(-((h[:, None] - 19) ** 2) / 4) + np.abs(r.normal(0, 0.3, (len(h), n)))
        self.buy = np.where((h >= 16)[:, None] & (h < 21)[:, None], self.peak, np.where((h >= 7)[:, None] & (h < 16)[:, None], self.day, self.night))
        self.bill = np.zeros(n)
        self.bought = np.zeros(n)
        self.sold = np.zeros(n)

    def observe(self):
        t = self.t
        hh = t * self.DT / 24 * 2 * np.pi
        return np.stack([self.soc, self.sun[t] / 8, self.load[t] / 5, self.buy[t] / 0.45, self.buy[t:t + 16].mean(0) / 0.45,
                         self.sell / 0.1, self.sun[t:t + 12].mean(0) / 8, np.full(self.n, np.sin(hh)), np.full(self.n, np.cos(hh)), self.buy[t:self.STEPS].max(0) / 0.45,
                         self.load[t:t + 12].mean(0) / 5, np.ones(self.n)], 1).astype(np.float32)

    def safe(self, act):
        act = np.where((act >= 3) & (self.soc <= self.RESERVE + 0.01), 0, act)   # the backup reserve is never used up
        act = np.where((act == 2) & (self.soc >= 0.99), 0, act)
        return act

    def _step(self, act):
        t, live = self.t, ~self.done
        sun, load = self.sun[t], self.load[t]
        room_in = (1 - self.soc) * self.cap_kwh / self.EFF / self.DT          # kW it could still take
        room_out = np.maximum(self.soc - self.RESERVE, 0) * self.cap_kwh * self.EFF / self.DT
        excess = np.maximum(sun - load, 0)
        charge = np.where(act == 1, np.minimum(excess, np.minimum(self.POWER, room_in)), np.where(act == 2, np.minimum(self.POWER, room_in), 0))
        need = np.maximum(load - sun, 0)
        out = np.where(act == 3, np.minimum(need, np.minimum(self.POWER, room_out)), np.where(act == 4, np.minimum(self.POWER, room_out), 0))
        grid = load - sun + charge - out                                    # + bought, - sold
        self.soc = np.clip(self.soc + live * (charge * self.EFF - out / self.EFF) * self.DT / self.cap_kwh, 0, 1)
        money = np.where(grid > 0, grid * self.buy[t], grid * self.sell) * self.DT * live
        self.bill += money
        self.bought += np.maximum(grid, 0) * self.DT * live
        self.sold += np.maximum(-grid, 0) * self.DT * live
        self.score -= money + 0.02 * (charge + out) * self.DT * live      # wear on the battery: 2 cents a kWh through it
        if t + 1 >= self.STEPS:
            self.score -= np.maximum(0.3 - self.soc, 0) * self.cap_kwh * 0.2   # don't empty it for tomorrow morning

    def report(self):
        return {'bill $': float(self.bill.mean()), 'bought kWh': float(self.bought.mean()), 'sold kWh': float(self.sold.mean()),
                'kept for the morning kWh': float((self.soc * self.cap_kwh).mean())}

    @staticmethod
    def rule(obs, env):
        """The usual setting: store spare sun, use the battery when the house needs more than the sun gives."""
        t = env.t
        return np.where(env.sun[t] > env.load[t], 1, 3)


# ── robot: crossing a room of moving people ─────────────────────────────────────────────────────────

class Robot(World):
    """A delivery robot in a busy room: a table somewhere in the middle (it can't go through it) and six people
    walking about (the shield keeps it from getting close to anyone). Straight at the goal (the rule) gets it
    stuck behind the table; Hermes learns to go round."""
    NAME = 'robot'
    OBS = 20
    ACTIONS = ('stop',) + tuple('go ' + d for d in ('E', 'NE', 'N', 'NW', 'W', 'SW', 'S', 'SE'))
    STEPS = 300                       # 30 seconds
    DT, SPEED, ROOM, PEOPLE = 0.1, 1.0, 10.0, 6
    HIT, CLOSE, GOAL = 0.5, 0.75, 0.4
    DIRS = np.array([[0, 0]] + [[np.cos(a), np.sin(a)] for a in np.arange(8) * np.pi / 4])

    def __init__(self, n, seed=0):
        super().__init__(n, seed)
        r = self.rng
        self.pos = r.uniform(0.5, 1.5, (n, 2)) + (r.random((n, 1)) < 0.5) * [8, 0]
        self.goal = np.stack([10 - self.pos[:, 0] + r.uniform(-0.5, 0.5, n), r.uniform(8, 9.5, n)], 1)
        self.ppl = r.uniform(1.5, 8.5, (n, self.PEOPLE, 2))
        ang = r.uniform(0, 2 * np.pi, (n, self.PEOPLE))
        self.pv = np.stack([np.cos(ang), np.sin(ang)], -1) * r.uniform(0.3, 1.1, (n, self.PEOPLE, 1))
        self.tc = np.stack([r.uniform(3.5, 6.5, n), r.uniform(4.2, 5.8, n)], 1)       # the table: centre, half sizes
        self.th = np.stack([r.uniform(1.2, 2.6, n), r.uniform(0.4, 0.8, n)], 1)
        inside = self._in_table(self.ppl)
        self.ppl = np.where(inside[..., None], self.ppl + np.stack([np.zeros_like(inside), np.full(inside.shape, 2.5)], -1) * np.sign(self.ppl[..., 1:] - self.tc[:, None, 1:]), self.ppl)
        self.reached = np.zeros(n, bool)
        self.hit = np.zeros(n, bool)
        self.when = np.zeros(n)

    def _in_table(self, p, pad=0.0):
        """p: (n, ..., 2) -> inside the table (with pad round it)?"""
        shape = (self.n,) + (1,) * (p.ndim - 2) + (2,)
        return (np.abs(p - self.tc.reshape(shape)) < self.th.reshape(shape) + pad).all(-1)

    def _near(self):
        rel = self.ppl - self.pos[:, None]
        d = np.linalg.norm(rel, axis=-1)
        order = np.argsort(d, 1)[:, :3]
        idx = np.arange(self.n)[:, None]
        return rel[idx, order], self.pv[idx, order], d[idx, order]

    def observe(self):
        g = self.goal - self.pos
        rel, vel, _ = self._near()
        return np.concatenate([g / self.ROOM, np.linalg.norm(g, axis=1, keepdims=True) / self.ROOM,
                               np.concatenate([rel / 5, vel], -1).reshape(self.n, 12),
                               (self.tc - self.pos) / 5, self.th / 5, np.ones((self.n, 1))], 1).astype(np.float32)

    def _clearance(self, act, ahead=4):
        """How close the robot would come to anyone in the next `ahead` steps, doing act."""
        step = self.DIRS[act] * self.SPEED * self.DT
        worst = np.full(self.n, np.inf)
        p = self.pos
        for k in range(1, ahead + 1):
            nxt = np.clip(p + step, 0.2, self.ROOM - 0.2)
            p = np.where(self._in_table(nxt, 0.25)[:, None], p, nxt)
            q = self.ppl + self.pv * self.DT * k
            worst = np.minimum(worst, np.linalg.norm(q - p[:, None], axis=-1).min(1))
        return worst

    def safe(self, act):
        clear = np.stack([self._clearance(np.full(self.n, a)) for a in range(9)], 1)
        bad = clear[np.arange(self.n), act] < self.CLOSE
        if not bad.any():
            return act
        # the safe move that gets closest to the goal; with none safe, the one that keeps furthest from everyone
        g = self.goal - self.pos
        toward = (self.DIRS @ (g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)).T).T
        score = np.where(clear >= self.CLOSE, toward + 2, clear)
        return np.where(bad, score.argmax(1), act)

    def _step(self, act):
        live = ~self.done
        new = np.clip(self.pos + live[:, None] * self.DIRS[act] * self.SPEED * self.DT, 0.2, self.ROOM - 0.2)
        self.pos = np.where(self._in_table(new, 0.25)[:, None], self.pos, new)          # the table is in the way
        moved = self.ppl + self.pv * self.DT
        bump = self._in_table(moved)
        self.pv = np.where(bump[..., None], -self.pv, self.pv)                         # people walk round it
        self.ppl = np.where(bump[..., None], self.ppl, moved)
        for k in (0, 1):                                      # people turn at the walls
            out = (self.ppl[..., k] < 0.3) | (self.ppl[..., k] > self.ROOM - 0.3)
            self.pv[..., k] = np.where(out, -self.pv[..., k], self.pv[..., k])
        d = np.linalg.norm(self.ppl - self.pos[:, None], axis=-1).min(1)
        hit = live & (d < self.HIT)
        there = live & (np.linalg.norm(self.goal - self.pos, axis=1) < self.GOAL)
        self.hit |= hit
        self.when = np.where(there & ~hit & ~self.reached, (self.t + 1) * self.DT, self.when)
        self.reached |= there & ~hit
        self.score += live * (-0.2 + (act == 0) * -0.05) + there * 100 - hit * 150
        self.done |= hit | there
        if self.t + 1 >= self.STEPS:
            self.score -= ~self.done * (30 + 5 * np.linalg.norm(self.goal - self.pos, axis=1))

    def report(self):
        took = self.when[self.reached]
        return {'reached %': 100 * float(self.reached.mean()), 'bumped into someone %': 100 * float(self.hit.mean()),
                'seconds to get there': float(took.mean()) if len(took) else 0.0}

    @staticmethod
    def rule(obs, env):
        """Straight at the goal (the shield still keeps it off people; nothing gets it round the table)."""
        g = env.goal - env.pos
        a = np.round(np.arctan2(g[:, 1], g[:, 0]) / (np.pi / 4)).astype(int) % 8
        return a + 1


# ── sorting: parcels on a line ──────────────────────────────────────────────────────────────────────

class Sorting(World):
    NAME = 'sorting'
    OBS = 11
    ACTIONS = ('to a person', 'bin A', 'bin B', 'chute C', 'reject')
    STEPS = 200                       # parcels a shift (a long, repetitive day of small judgements)

    def __init__(self, n, seed=0):
        super().__init__(n, seed)
        self.right = np.zeros(n)
        self.broken = np.zeros(n)
        self.manual = np.zeros(n)
        self.recent = np.zeros((n, 20))
        self.damaged_rate = np.full(n, 0.06)                       # how often a parcel arrives damaged
        self.fragile_rate = np.full(n, 0.15)
        self.no_label_rate = np.full(n, 0.04)
        self._like()
        self._next()

    def _next(self):
        r, n = self.rng, self.n
        self.dest = r.integers(0, 3, n)
        self.conf = r.beta(5, 1.6, n)                               # how sure the label reader is
        wrong = r.random(n) > self.conf
        self.label = np.where(wrong, (self.dest + r.integers(1, 3, n)) % 3, self.dest)
        self.missing = r.random(n) < self.no_label_rate
        self.declared = r.uniform(0.2, 20, n)
        self.damaged = r.random(n) < self.damaged_rate
        self.weight = self.declared * np.where(self.damaged & (r.random(n) < 0.6), r.uniform(0.5, 0.85, n), r.normal(1, 0.03, n))
        self.dent = np.clip(np.where(self.damaged, r.normal(0.65, 0.2, n), r.normal(0.2, 0.15, n)), 0, 1)
        self.fragile = r.random(n) < self.fragile_rate

    def observe(self):
        lab = np.eye(3)[self.label] * ~self.missing[:, None]
        return np.concatenate([lab, np.stack([self.conf * ~self.missing, self.missing * 1.0, self.weight / 20,
                                              (self.weight - self.declared) / self.declared, self.dent, self.fragile * 1.0,
                                              self.recent.mean(1), np.ones(self.n)], 1)], 1).astype(np.float32)

    def safe(self, act):
        return np.where(self.fragile & (act == 3), 0, act)             # nothing fragile goes down the chute

    def _step(self, act):
        live = ~self.done
        to_bin = (act >= 1) & (act <= 3)
        good_bin = to_bin & (act - 1 == self.dest) & ~self.damaged
        bad_bin = to_bin & ((act - 1 != self.dest) | self.damaged)
        rej = act == 4
        busy = self.recent.mean(1)                                      # the person checking gets swamped
        pts = good_bin * 1.0 - bad_bin * np.where(self.damaged, 3.0, 2.0) + rej * np.where(self.damaged, 0.8, -1.0)
        pts += (act == 0) * (0.6 - 0.4 - 1.5 * np.maximum(busy - 0.3, 0))
        self.score += pts * live
        self.right += (good_bin | (rej & self.damaged) | (act == 0)) * live
        self.broken += (to_bin & self.damaged) * live
        self.manual += (act == 0) * live
        self.recent = np.concatenate([self.recent[:, 1:], (act == 0)[:, None] * 1.0], 1)
        self._next()

    def report(self):
        return {'handled right %': 100 * float(self.right.mean()) / self.STEPS, 'damaged sent on': float(self.broken.mean()),
                'to a person %': 100 * float(self.manual.mean()) / self.STEPS}

    @staticmethod
    def rule(obs, env):
        """Trust the label (a person if there's none); reject if the dent sensor says so."""
        return np.where(env.missing, 0, np.where(env.dent > 0.6, 4, env.label + 1))


# ── the lander, as a skill like the others ──────────────────────────────────────────────────────────

class Lander(Landers):
    NAME = 'lander'
    OBS = 9
    ACTIONS = ('nothing', 'main engine', 'turn left', 'turn right')
    STEPS = 320

    def __init__(self, n, seed=0, wind=0.0):
        super().__init__(n, seed, wind)
        self.overrides = 0

    def safe(self, act):
        x, y, vx, vy, a, w = self.s.T
        # close to the ground, falling fast, and upright: the main engine, whatever the pilot says
        return np.where((y < 0.35) & (vy < -0.9) & (np.abs(a) < 0.5), 1, act)

    def step(self, act):
        act = np.asarray(act).astype(int)
        safe = self.safe(act)
        self.overrides += int(((safe != act) & ~self.done).sum())
        return super().step(safe)

    def report(self):
        return {'landed %': 100 * float(self.landed.mean()), 'fuel': float(self.fuel.mean())}

    @staticmethod
    def rule(obs, env):
        x, y, vx, vy, a, w = env.s.T
        err = a - np.clip(0.5 * x + 0.8 * vx, -0.4, 0.4)
        turn = np.where(err + 0.4 * w > 0.05, 3, np.where(err + 0.4 * w < -0.05, 2, 0))
        return np.where((vy < -0.25 - 0.4 * y) & (np.abs(err) < 0.3), 1, turn)


SKILLS = {w.NAME: w for w in (Home, Battery, Robot, Sorting, Lander)}

LIKE = {}


def set_like(like):
    """Specialise: from now on every world is made like yours. like: {setting: number or [low, high]}, e.g.
    {"tau": [12, 14], "leave_hour": 8, "back_hour": [17, 18], "mean_out": [-2, 10]} for a home (see examples/).
    A world that isn't a home or a battery takes its own settings the same way."""
    LIKE.clear()
    LIKE.update(like or {})


SIZES = {'lander': (9, 32, 32, 4)}          # the others: (OBS, 64, 64, actions)


def sizes(skill):
    W = SKILLS[skill]
    return SIZES.get(skill, (W.OBS, 64, 64, len(W.ACTIONS)))


def make(skill, n, seed=0, wind=0.0):
    if LIKE and skill in ('robot', 'lander'):
        raise SystemExit('the %s has no settings to make it like yours yet' % skill)
    return SKILLS[skill](n, seed, wind) if skill == 'lander' else SKILLS[skill](n, seed)


def run(skill, decide, n=64, seed=0, wind=0.0):
    """Run n copies of a world with decide(obs, env) -> actions until they're done. Returns the world."""
    env = make(skill, n, seed, wind)
    while not env.done.all():
        env.step(decide(env.observe(), env))
    return env
