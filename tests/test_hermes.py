"""Hermes: the lander behaves, the pilot learns with only forward passes, and the int8 pilot is Hyperion's."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hyperion_engine as he  # noqa: E402
from hermes.es import ES, ranks  # noqa: E402
from hermes.lander import Landers, fly  # noqa: E402
from hermes.plan import plan_act  # noqa: E402
from hermes.policy import Pilot, chip_act, export  # noqa: E402

HOST = os.environ.get('HYPERION_HOST') or os.path.join(os.path.dirname(__file__), '..', '..', 'hyperion-hardware', 'host')


def steady_hand(obs, env):
    """A pilot written by hand (lean back towards the pad, brake for the height): proof it can be done."""
    x, y, vx, vy, a, w = env.s.T
    err = a - np.clip(0.5 * x + 0.8 * vx, -0.4, 0.4)
    turn = np.where(err + 0.4 * w > 0.05, 3, np.where(err + 0.4 * w < -0.05, 2, 0))
    return np.where((vy < -0.25 - 0.4 * y) & (np.abs(err) < 0.3), 1, turn)


class Lander(unittest.TestCase):
    def test_falling_crashes_and_a_steady_hand_lands(self):
        env = fly(lambda obs, env: np.zeros(env.n, int), n=20, seed=1)
        self.assertEqual(env.landed.sum(), 0)
        self.assertTrue((env.result() < 0).all())
        env = fly(steady_hand, n=100, seed=2)
        self.assertGreater(env.landed.mean(), 0.85)
        self.assertGreater(env.result().mean(), 60)

    def test_down_means_still(self):
        env = Landers(4, seed=3)
        env.s[:, 1] = 0.01
        env.s[:, 3] = -0.5
        env.step(np.zeros(4, int))
        self.assertTrue(env.done.all())
        before = env.s.copy()
        env.step(np.ones(4, int))
        self.assertTrue(np.array_equal(before, env.s))

    def test_thinking_ahead_leaves_the_landers_alone(self):
        env = Landers(5, seed=4)
        before = env.s.copy()
        moves = plan_act(Pilot(seed=1), he.Engine('numpy'), env, ahead=6)
        self.assertEqual(moves.shape, (5,))
        self.assertTrue(((moves >= 0) & (moves < 4)).all())
        self.assertTrue(np.array_equal(before, env.s))


class Learning(unittest.TestCase):
    def test_ranks(self):
        self.assertEqual(ranks([3, 1, 2]).tolist(), [0.5, -0.5, 0.0])
        self.assertEqual(ranks([5, 5, 5, 5]).tolist(), [0.0, 0.0, 0.0, 0.0])   # all the same: nothing to learn

    def test_it_gets_better_with_only_forward_passes(self):
        eng = he.Engine('numpy')
        es = ES(Pilot(seed=0), pairs=8, sigma=0.1, lr=0.05, seed=0)
        crowd = [es.generation(eng, landers=12, seed=g)[0] for g in range(40)]
        self.assertGreater(np.mean(crowd[-8:]), np.mean(crowd[:5]) + 15, crowd)
        self.assertGreater(eng.calls, 40 * 16 * 3)   # every look at the landers was a multiply on the engine


class Int8(unittest.TestCase):
    def setUp(self):
        # an untrained pilot is enough here: what's checked is that its int8 copy decides the same way
        self.eng = he.Engine('numpy')
        self.pilot = Pilot(seed=5)
        self.chip = export(self.pilot, self.eng, n=48)

    def test_the_int8_pilot_is_whole_numbers_and_shifts(self):
        self.assertEqual(len(self.chip['layers']), 3)
        for layer in self.chip['layers']:
            w = np.array(layer['w'])
            self.assertTrue((np.abs(w) <= 127).all())
        self.assertIsNone(self.chip['layers'][-1]['shift'])
        # by hand, in Python's whole numbers: the same moves as the engine's
        obs = Landers(64, seed=6).observe()
        q = np.clip(np.rint(obs / np.array(self.chip['in_scale'])), -127, 127).astype(np.int64)
        h = q
        for layer in self.chip['layers']:
            acc = h @ np.array(layer['w'], dtype=np.int64)
            if layer['shift'] is None:
                break
            s = layer['shift']
            h = np.clip((np.maximum(acc, 0) + ((1 << (s - 1)) if s else 0)) >> s, -128, 127)
        self.assertEqual(np.argmax(acc, 1).tolist(), chip_act(self.eng, self.chip, obs).tolist())

    def test_the_int8_pilot_mostly_agrees_with_the_ordinary_one(self):
        env = Landers(400, seed=7)
        obs = env.observe()
        same = (chip_act(self.eng, self.chip, obs) == self.pilot.act(he.Engine('float'), obs)).mean()
        self.assertGreater(same, 0.85)

    @unittest.skipUnless(os.path.exists(os.path.join(HOST, 'hyperion_board.py')), 'hyperion-hardware is not next to this folder')
    def test_the_pretend_board_flies_it_the_same(self):
        obs = Landers(20, seed=8).observe()
        fake = he.Engine('fake', host=HOST)
        self.assertEqual(chip_act(fake, self.chip, obs).tolist(), chip_act(self.eng, self.chip, obs).tolist())
        self.assertEqual(self.pilot.act(fake, obs).tolist(), self.pilot.act(self.eng, obs).tolist())

    def test_saves_and_loads(self):
        with tempfile.TemporaryDirectory() as d:
            self.pilot.save(os.path.join(d, 'p.npz'), {'generation': 3})
            p2, extra = Pilot.load(os.path.join(d, 'p.npz'))
        self.assertEqual(extra, {'generation': 3})
        self.assertTrue(np.array_equal(self.pilot.flat(), p2.flat()))


if __name__ == '__main__':
    unittest.main()
