"""Hermes in a real home: a decision says why, and a whole night is flown 5 minutes at a time."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hermes.live import Home, night, reason, thermostat  # noqa: E402
from hermes.policy import Pilot  # noqa: E402
from hermes.skills import Home as HomeWorld  # noqa: E402


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.path = os.path.join(cls.dir, 'home.npz')
        Pilot(sizes=(HomeWorld.OBS, 16, 16, len(HomeWorld.ACTIONS)), seed=3).save(cls.path)
        cls.home = Home(cls.path)

    def test_a_decision_says_why_in_plain_words(self):
        d = self.home.decide(inside=18, outside=-5, someone_home=False, minutes_until_home=30, price=0.12, price_soon=0.12, hour=21)
        self.assertIn(d['action'], HomeWorld.ACTIONS)
        self.assertTrue(d['why'].startswith('Hermes chose '))
        self.assertIn('nobody\'s home for another 30 minutes', d['why'])
        cold = self.home.decide(inside=10, outside=-5, someone_home=False, minutes_until_home=0, price=0.12, price_soon=0.12, hour=3)
        self.assertEqual(cold['action'], 'heat high')                        # the shield: never let the pipes freeze
        self.assertIn('freezing', cold['why'])

    def test_reasons(self):
        self.assertIn('below the comfortable', reason('heat high', 18, -5, True, 0, 0.12, 0.12))
        self.assertIn('already in the comfortable', reason('off', 21, -5, True, 0, 0.12, 0.12))
        self.assertIn('cheaper now', reason('heat low', 21, -5, True, 0, 0.12, 0.30))
        self.assertIn('warms the house before anyone is back', reason('heat low', 18, -5, False, 20, 0.12, 0.12))
        self.assertIn('doesn\'t pay to keep an empty house warm', reason('off', 18, -5, False, 30, 0.12, 0.12))

    def test_the_thermostat_heats_only_when_someone_is_home_and_it_is_cold(self):
        self.assertEqual(thermostat(18, True), 2)
        self.assertEqual(thermostat(18, False), 0)
        self.assertEqual(thermostat(22, True), 0)

    def test_a_night_with_the_thermostat(self):
        n = night(None, inside=18, outside=-5, start=21, until=7, someone_home=False, minutes_until_home=30, price=0.12)
        self.assertEqual(len(n['hours']), 10)                               # 21:00 to 7:00
        self.assertEqual(n['hours'][0]['from'], 21)
        self.assertEqual(sum(sum(h['minutes'].values()) for h in n['hours']), 600)
        self.assertGreater(n['kwh'], 0)
        self.assertAlmostEqual(n['cost'], n['kwh'] * 0.12, places=6)
        self.assertGreater(n['cold_minutes'], 0)                            # (it only starts once they're home)
        self.assertFalse(n['warm_at_arrival'])
        self.assertGreaterEqual(n['coldest_home'], 17)
        self.assertEqual(n['outside_low'], -9)

    def test_a_night_with_hermes_and_a_cheap_night_rate(self):
        n = night(self.home, inside=19, outside=0, start=22, until=6, someone_home=True, price=0.30, night_price=0.10, house='leaky')
        self.assertEqual(len(n['hours']), 8)
        self.assertEqual(n['by'], 'Hermes')
        self.assertEqual(n['house'], 'leaky')
        self.assertGreaterEqual(n['cost'], n['kwh'] * 0.10 - 1e-9)
        self.assertLessEqual(n['cost'], n['kwh'] * 0.30 + 1e-9)
        for h in n['hours']:
            self.assertGreater(h['inside'], 10)                              # (the shield keeps it from freezing whatever it learned)


if __name__ == '__main__':
    unittest.main()
