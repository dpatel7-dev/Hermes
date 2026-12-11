"""Hermes in a real home: from today's readings to a decision (and why), for Home Assistant or a script.

    from hermes.live import Home
    home = Home('runs/hermes/home.npz')
    home.decide(inside=19.2, outside=3.0, someone_home=True, minutes_until_home=0, price=0.13,
                price_soon=0.21, hour=17.5)
    -> {'action': 'heat low', 'safe': True, 'why': '...'}

    from hermes.live import night
    night(home, inside=18, outside=-5, start=21, until=7, someone_home=False, minutes_until_home=30, price=0.12)
    -> the whole night, 5 minutes at a time: what it does each hour, how warm it keeps the house, what it costs,
       and the same night with an ordinary thermostat (home=None: the thermostat alone)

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
        got = self._pick(obs, safe)
        got['why'] += ': ' + reason(got['action'], inside, outside, someone_home, minutes_until_home, price, price_soon)
        return got


def reason(action, inside, outside, someone_home, minutes_until_home, price, price_soon):
    """Why a decision makes sense, in plain words, from what Hermes was shown (what it can see, not its weights)."""
    lo, hi = HomeWorld.LOW, HomeWorld.HIGH
    now = '%.1f°C inside' % inside
    if inside < 12 and action.startswith('heat'):
        return '%s is close to freezing pipes, so it heats whoever is home' % now
    if inside > 31 and action.startswith('cool'):
        return '%s is too hot for the house itself' % now
    soon = ' (power goes from $%.2f to $%.2f/kWh soon, so it\'s cheaper now)' % (price, price_soon) if price_soon > price + 0.005 else ''
    later = ' (power is $%.2f/kWh now and $%.2f soon, so it waits for the cheaper hour)' % (price, price_soon) if price_soon < price - 0.005 else ''
    if someone_home:
        if action.startswith('heat'):
            return ('%s is below the comfortable %g-%g°C with someone home' % (now, lo, hi) if inside < lo else
                    '%s is comfortable, but it\'s %.1f°C out, so it keeps the warmth up before it drops%s' % (now, outside, soon))
        if action.startswith('cool'):
            return ('%s is above the comfortable %g-%g°C with someone home' % (now, lo, hi) if inside > hi else
                    '%s is comfortable, but it\'s %.1f°C out, so it cools a little ahead%s' % (now, outside, soon))
        return ('%s is already in the comfortable %g-%g°C' % (now, lo, hi) if lo <= inside <= hi else
                '%s, and it lets it drift for now%s' % (now, later))
    away = 'nobody\'s home for another %d minutes' % round(minutes_until_home) if minutes_until_home else 'nobody\'s home'
    if action.startswith('heat'):
        return '%s, but at %s it warms the house before anyone is back%s' % (away, now, soon)
    if action.startswith('cool'):
        return '%s, but at %s it cools the house before anyone is back%s' % (away, now, soon)
    return '%s, so it doesn\'t pay to keep an empty house warm yet (%s); it checks again every 5 minutes%s' % (away, now, later)


# ── a whole night (or any stretch of hours), 5 minutes at a time ────────────────────────────────────────────
HOUSES = {'leaky': (8.0, 1.8), 'average': (14.0, 2.25), 'snug': (20.0, 2.7)}   # hours to drift to the outside, kWh of heat a degree


def thermostat(inside, someone_home):
    """The ordinary thermostat Hermes is measured against: 20.5-23.5°C with someone home, 16-28°C without, full power."""
    lo, hi = (20.5, 23.5) if someone_home else (16.0, 28.0)
    return 2 if inside < lo else 4 if inside > hi else 0


def _shield(a, inside, occ):
    sign = HomeWorld.SIGN
    if inside < 12:
        return 2
    if inside > 31:
        return 4
    if occ and inside < HomeWorld.LOW - 2 and sign[a] <= 0:
        return 1
    if occ and inside > HomeWorld.HIGH + 2 and sign[a] >= 0:
        return 3
    return a


def night(home=None, inside=19.0, outside=0.0, outside_low=None, start=21.0, until=7.0, someone_home=True, minutes_until_home=0,
          leave=None, price=0.15, night_price=None, cheap_from=23.0, cheap_until=7.0, house='average'):
    """Fly the hours from start to until (wrapping past midnight), deciding every 5 minutes: Hermes (home, a Home) or
    the ordinary thermostat (None). The outside cools to outside_low by 5 am (4 degrees below outside if not said),
    then warms a little. Someone is home from minutes_until_home on (now, if someone_home) until leave (an hour of the
    day, or never). Returns what happened, hour by hour, and in all."""
    tau, cap = HOUSES.get(house, HOUSES['average'])
    low = outside - 4.0 if outside_low is None else float(outside_low)
    span = (until - start) % 24 or 24.0
    steps = int(round(span * 12))
    to5 = (5.0 - start) % 24
    arrive = 0.0 if someone_home else max(0.0, float(minutes_until_home or 0))
    gone = ((leave - start) % 24) * 60 if leave is not None else None
    names = HomeWorld.ACTIONS

    def out_at(x):                                       # x: hours since start
        if x <= to5 or to5 == 0:
            return outside + (low - outside) * (x / to5 if to5 else 1.0)
        return low + min(1.0, (x - to5) / 6.0) * (outside - low) * 0.5

    def price_at(h):
        cheap = night_price is not None and ((h - cheap_from) % 24) < ((cheap_until - cheap_from) % 24)
        return float(night_price) if cheap else float(price)

    def occupied(m):                                     # m: minutes since start
        return m >= arrive and (gone is None or m < gone)

    T, kwh, cost, cold, coldest = float(inside), 0.0, 0.0, 0, None
    hours, warm_from = [], None
    for k in range(steps):
        m, x = k * 5.0, k * 5.0 / 60
        h = (start + x) % 24
        occ, o, p = occupied(m), out_at(x), price_at(h)
        soon = sum(price_at((h + j / 12) % 24) for j in range(0, 24, 4)) / 6
        if home is not None:
            until_home = 0 if occ else (arrive - m if m < arrive else 720)
            a = names.index(home.decide(inside=T, outside=o, someone_home=occ, minutes_until_home=until_home, price=p,
                                        price_soon=soon, hour=h)['action'])
        else:
            a = _shield(thermostat(T, occ), T, occ)
        if k % 12 == 0:
            hours.append({'from': h, 'inside': T, 'outside': o, 'home': occ, 'minutes': {}})
        hours[-1]['minutes'][names[a]] = hours[-1]['minutes'].get(names[a], 0) + 5
        hours[-1]['home_minutes'] = hours[-1].get('home_minutes', 0) + (5 if occ else 0)
        T += HomeWorld.DT * (-(T - o) / tau + HomeWorld.SIGN[a] * HomeWorld.POWER[a] * HomeWorld.COP / cap)
        use = HomeWorld.POWER[a] * HomeWorld.DT
        kwh, cost = kwh + use, cost + use * p
        if occupied(m + 5):
            if T < HomeWorld.LOW - 0.05:
                cold += 5
            coldest = T if coldest is None else min(coldest, T)
            if warm_from is None and T >= HomeWorld.LOW - 0.05:
                warm_from = m + 5
        hours[-1]['until_inside'] = T
    return {'by': 'Hermes' if home is not None else 'an ordinary thermostat', 'start': start, 'until': (start + span) % 24,
            'hours': hours, 'kwh': kwh, 'cost': cost, 'end_inside': T, 'cold_minutes': cold, 'coldest_home': coldest,
            'arrive': arrive, 'warm_at_arrival': warm_from is not None and warm_from <= arrive + 5 if arrive else None,
            'house': house if house in HOUSES else 'average', 'outside_low': low}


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
