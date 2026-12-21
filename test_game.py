import json
import unittest
from evaluate import episode
from game import Game, menu, settle
from policies import Trader, Uniform
from replay import replay


class Tests(unittest.TestCase):
    def test_replay(self):
        for seat in range(3):
            for held in (False, True):
                row, moves = episode(Uniform(42), 19, seat, held)
                self.assertEqual(replay(json.loads(json.dumps(row))), moves)

    def test_hidden(self):
        g = Game()
        o, actions = g.reset(1, 0, [Trader("greedy")] * 2)
        g.hands[1] = [0] * 4
        self.assertEqual(next(g.decision(0)), (o, actions))
        self.assertEqual(
            set(o),
            set("seat hand scores used contracts round offer counter history".split()),
        )
        self.assertEqual(
            menu(dict(o, counter=True, offer=(1, 0, 2, 3))), ["reject", "accept"]
        )

    def test_atomic(self):
        hands = [[1, 0, 0, 0], [0, 1, 0, 0]]
        before = list(map(sum, zip(*hands)))
        self.assertEqual(settle(hands, (0, 1, 0, 1)), "accepted")
        self.assertEqual(list(map(sum, zip(*hands))), before)
        for offer in [(0, 1, 0, 2), (0, 1, 1, 3), (0, 1, 2, 0)]:
            self.assertEqual(settle(hands, offer), "failed")
            self.assertEqual(hands, [[0, 1, 0, 0], [1, 0, 0, 0]])

    def test_rounds(self):
        class Pass:
            def choose_action(self, observation, available_actions):
                return "pass"

        rewards = set()
        for seed in range(40):
            g = Game()
            g.reset(seed, 0, [Pass()] * 2)
            for r in range(8):
                _, _, reward, done = g.step("pass")
                self.assertEqual(done, r == 7)
                if not done:
                    self.assertEqual(reward, 0)
            self.assertEqual(
                [i for _, i, _ in g.events],
                [(r + k) % 3 for r in range(8) for k in range(3)],
            )
            diff = g.scores[0] - max(g.scores[1:])
            self.assertEqual(reward, (diff > 0) - (diff < 0))
            rewards.add(reward)
        self.assertEqual(rewards, {-1, 0, 1})
