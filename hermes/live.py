"""Hermes in a real home: from today's readings to a decision (and why), for Home Assistant or a script.

    from hermes.live import Home
    home = Home('runs/hermes/home.npz')
    home.decide(inside=19.2, outside=3.0, someone_home=True, minutes_until_home=0, price=0.13,
                price_soon=0.21, hour=17.5)
    -> {'action': 'heat low', 'safe': True, 'why': '...'}

The readings become exactly what Hermes saw in training, and the same safety shield goes first.
"""
import math

import numpy as np

import hyperion_engine
from .policy import Pilot
from .skills import Battery as BatteryWorld
from .skills import Home as HomeWorld


class _Live:
    WORLD = None

    def __init__(self, path, backend='numpy', **kw):
        self.pilot, self.extra = Pilot.load(path)
        self.eng = hyperion_engine.Engine(backend, **kw)

    def _pick(self, obs, safe):
        scores = self.pilot.scores(self.eng, obs[None])[0]
        want = int(np.argmax(scores))
        act = int(safe(want))
        names = self.WORLD.ACTIONS
        why = 'Hermes chose %s' % names[want] + ('' if act == want else '; the safety shield changed it to %s' % names[act])
        return {'action': names[act], 'safe': act == want, 'why': why, 'scores': dict(zip(names, map(float, scores)))}


class Home(_Live):
    WORLD = HomeWorld

    def decide(self, inside, outside, someone_home, minutes_until_home, price, price_soon, hour):
        occ = 1.0 if someone_home else 0.0
        tt = hour / 24 * 2 * math.pi
        lo, hi = HomeWorld.LOW, HomeWorld.HIGH
        obs = np.array([inside / 30, outside / 30, occ * max(lo - inside, 0) / 5, occ * max(inside - hi, 0) / 5, occ,
                        min(minutes_until_home / 5, 144) / 144, price / 0.4, price_soon / 0.4, math.sin(tt), math.cos(tt),
                        (inside - outside) / 30, 1.0], dtype=np.float32)

        def safe(a):
            sign = HomeWorld.SIGN
            if inside < 12:
                return 2
            if inside > 31:
                return 4
            if occ and inside < lo - 2 and sign[a] <= 0:
                return 1
            if occ and inside > hi + 2 and sign[a] >= 0:
                return 3
            return a
        return self._pick(obs, safe)


class Battery(_Live):
    WORLD = BatteryWorld

    def decide(self, charge, solar_kw, house_kw, price, price_next_4h, sell_price, solar_next_3h_kw, hour, highest_price_today, house_next_3h_kw):
        """charge: 0-1 (how full the battery is)."""
        hh = hour / 24 * 2 * math.pi
        obs = np.array([charge, solar_kw / 8, house_kw / 5, price / 0.45, price_next_4h / 0.45, sell_price / 0.1, solar_next_3h_kw / 8,
                        math.sin(hh), math.cos(hh), highest_price_today / 0.45, house_next_3h_kw / 5, 1.0], dtype=np.float32)

        def safe(a):
            if a >= 3 and charge <= BatteryWorld.RESERVE + 0.01:
                return 0
            if a == 2 and charge >= 0.99:
                return 0
            return a
        return self._pick(obs, safe)
