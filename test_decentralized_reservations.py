from itertools import combinations
from math import isclose
from random import Random
import unittest

from decentralized_reservations import PeerNetwork, PrefixGame, acceptance, coordinate


class PeerReservationTests(unittest.TestCase):
    def test_indexed_mcu_equals_shared_potential_difference(self):
        paths = {("A", "B", "F"): .35, ("B", "C"): .25, ("D", "A"): .25, (): .15}
        game = PrefixGame(paths, {"F"}, 3, .25)
        for count in range(3):
            for selected in combinations(game.candidates, count):
                ready = game.buffered.union(selected)
                for crop in set(game.candidates) - ready:
                    indexed = game.gain(crop, ready.__contains__) - game.cutoff
                    self.assertAlmostEqual(indexed, game.value((*selected, crop)) - game.value(selected))

    def test_subscribers_get_releases_and_leases_reject_conflicts(self):
        game = PrefixGame({("A", "B", "C"): 1}, (), 3, 0)
        network = PeerNetwork(game, "dependency", Random(3))
        first, second, third = network.peers
        self.assertIsNone(second.owner("A"))
        network.holder = first.id
        first.switch("A")
        self.assertEqual(second.owner("A"), first.id)
        self.assertNotIn("A", third.view)
        network.holder = second.id
        with self.assertRaisesRegex(RuntimeError, "collided"):
            second.switch("A")
        network.holder = first.id
        first.switch(None)
        self.assertIsNone(second.owner("A"))
        second_id = second.id
        network.holder = second_id
        second.switch("A")
        self.assertEqual(third.owner("A"), second_id)
        with self.assertRaisesRegex(RuntimeError, "token holder"):
            first.switch("B")

    def test_both_peer_modes_use_same_decisions_and_blll_matches_central(self):
        paths = {("A",): .4, ("B", "C", "F"): .4, ("D",): .2}
        for method in ("decentralized_br", "decentralized_blll"):
            for seed in range(10):
                exact, local = coordinate(paths, {"F"}, 3, .25, method, seed=seed, measure_optimum=True)
                broadcast, sent = coordinate(paths, {"F"}, 3, .25, method, seed=seed, communication="broadcast")
                self.assertEqual(exact, broadcast)
                self.assertEqual(local["revisions"], sent["revisions"])
                active = [item for item in exact if item is not None]
                self.assertEqual(len(active), len(set(active)))
                self.assertGreaterEqual(local["optimality_gap"], 0.0)
                if method == "decentralized_blll":
                    central, stats = coordinate(paths, {"F"}, 3, .25, "conditional_blll", seed=seed)
                    self.assertEqual(exact, central)
                    self.assertEqual(local["revisions"], stats["revisions"])

    def test_beneficial_unilateral_revision_matches_central_sweep(self):
        paths = {("B",): .40, ("C",): .32, ("D", "C", "E", "F"): .28}
        proposed, values = coordinate(paths, {"F"}, 3, .25, "decentralized_br", measure_optimum=True)
        self.assertEqual(set(proposed), {"C", "D", "E"})
        self.assertAlmostEqual(values["potential"], .69)
        self.assertAlmostEqual(values["optimality_gap"], 0)
        self.assertGreater(values["revisions"], 3)

    def test_strict_tie_stays_idle_and_token_has_no_zero_slot_work(self):
        self.assertEqual(coordinate({("A",): .25}, (), 2, .25, "decentralized_br")[0], (None, None))
        self.assertEqual(coordinate({("A",): .25}, (), 2, .25, "conditional_batch")[0], ("A", None))
        for method in ("decentralized_br", "decentralized_blll"):
            self.assertEqual(coordinate({("A",): 1}, (), 0, .25, method)[0], ())
            self.assertEqual(coordinate({(): 1}, (), 4, .25, method)[0], (None,) * 4)

    def test_logistic_rule_has_the_exact_potential_acceptance_ratio(self):
        from math import exp
        for delta in (-.8, -.25, 0, .20, .5):
            self.assertTrue(isclose(acceptance(delta, 12) / acceptance(-delta, 12), exp(12 * delta)))


if __name__ == "__main__":
    unittest.main()
