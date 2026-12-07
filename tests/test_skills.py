"""Hermes's real-life skills: each world makes sense, the ordinary rule beats random, the safety shield always
wins, and Hermes learns a skill with only forward passes."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hyperion_engine as he  # noqa: E402
from hermes.es import ES  # noqa: E402
from hermes.plan import plan_act  # noqa: E402
from hermes.policy import Pilot, chip_act, export  # noqa: E402
from hermes.skills import SKILLS, Battery, Home, Robot, Sorting, make, run, sizes  # noqa: E402


def random_moves(obs, env):
    return env.rng.integers(0, len(env.ACTIONS), env.n)


class Worlds(unittest.TestCase):
    def test_every_world(self):
        for name, W in SKILLS.items():
            env = make(name, 8, seed=1)
            obs = env.observe()
            self.assertEqual(obs.shape, (8, W.OBS), name)
            self.assertTrue(np.isfinite(obs).all(), name)
            self.assertTrue((obs[:, -1] == 1).all(), name)
            rule, rnd = run(name, W.rule, 48, seed=2), run(name, random_moves, 48, seed=2)
            self.assertGreater(rule.result().mean(), rnd.result().mean(), name)
            self.assertTrue(rule.done.all())
            self.assertTrue(rule.report())

    def test_the_shield_always_wins(self):
        # home: whatever Hermes says, it never gets to freezing
        env = Home(32, seed=3)
        env.mean_out[:] = -4
        env.T[:] = 12.5
        lowest = []
        while not env.done.all():
            env.step(np.zeros(32, int))          # "off", every time
            lowest.append(env.T.min())
        self.assertGreater(min(lowest), 11.0)
        # battery: the backup reserve is never used
        env = Battery(32, seed=4)
        while not env.done.all():
            env.step(np.full(32, 4))             # "sell everything", every time
            self.assertTrue((env.soc >= env.RESERVE - 1e-9).all())
        # sorting: nothing fragile down the chute
        env = Sorting(16, seed=5)
        for _ in range(50):
            fragile = env.fragile.copy()
            self.assertTrue((env.safe(np.full(16, 3))[fragile] == 0).all())
            env.step(np.full(16, 3))
        # robot: driving blind at the goal, the shield keeps it off people nearly always
        self.assertLess(run('robot', Robot.rule, 64, seed=6).hit.mean(), 0.06)

    def test_thinking_ahead_works_for_any_skill(self):
        env = make('sorting', 6, seed=7)
        moves = plan_act(Pilot(sizes('sorting'), seed=1), he.Engine('numpy'), env, ahead=3)
        self.assertEqual(moves.shape, (6,))
        self.assertEqual(env.t, 0)


class Learning(unittest.TestCase):
    def test_copying_the_rule_first(self):
        from hermes.imitate import imitate
        eng = he.Engine('numpy')
        for skill in ('sorting', 'robot'):
            p = Pilot(sizes(skill), seed=0)
            agree = imitate(p, skill, rounds=2, worlds=32, steps=600, log=None)
            self.assertGreater(agree, 0.9, skill)
            mine = run(skill, lambda obs, env: p.act(eng, obs), 64, seed=9).result().mean()
            rule = run(skill, SKILLS[skill].rule, 64, seed=9).result().mean()
            self.assertGreater(mine, rule - 0.15 * abs(rule) - 3, skill)

    def test_worlds_like_yours(self):
        from hermes import skills
        try:
            skills.set_like({'leave_hour': 8, 'tau': [12, 14]})
            env = make('home', 16, seed=1)
            self.assertTrue((env.leave == 96).all())
            self.assertTrue(((env.tau >= 12) & (env.tau <= 14)).all())
            skills.set_like({'cap_kwh': 27, 'peak': 0.5})
            env = make('battery', 4, seed=1)
            self.assertTrue((env.cap_kwh == 27).all() and (env.buy.max(0) == 0.5).all())
            skills.set_like({'no_such_thing': 1})
            self.assertRaises(SystemExit, make, 'home', 2)
        finally:
            skills.set_like({})

    def test_the_table_is_solid(self):
        env = Robot(16, seed=11)
        for _ in range(200):
            env.step(np.full(16, 3))                                   # "go N", straight through, every time
            self.assertFalse(env._in_table(env.pos[:, None, :], 0.2).any())

    def test_hermes_learns_the_home(self):
        eng = he.Engine('numpy')
        p = Pilot(sizes('home'), seed=0)
        es = ES(p, pairs=8, sigma=0.08, lr=0.05, seed=0, skill='home')
        crowd = [es.generation(eng, 8, seed=g)[0] for g in range(25)]
        self.assertGreater(np.mean(crowd[-5:]), np.mean(crowd[:5]))

    def test_the_int8_pilot_for_a_skill(self):
        eng = he.Engine('numpy')
        p = Pilot(sizes('battery'), seed=3)
        chip = export(p, eng, n=16, skill='battery')
        obs = make('battery', 64, seed=8).observe()
        same = (chip_act(eng, chip, obs) == p.act(he.Engine('float'), obs)).mean()
        self.assertGreater(same, 0.8)


if __name__ == '__main__':
    unittest.main()
