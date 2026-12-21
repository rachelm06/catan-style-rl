"""Three ports. Offers are (sender, recipient, give, request)."""

from random import Random

CARGO = ("tea", "silk", "salt", "clay")
CONTRACTS = (
    (5, (2, 1, 0, 1)),
    (4, (0, 2, 1, 0)),
    (4, (1, 0, 2, 0)),
    (3, (0, 0, 1, 2)),
    (2, (1, 0, 0, 1)),
    (2, (0, 1, 1, 0)),
)


def settle(hands, offer):
    a, b, x, y = offer
    if not hands[a][x] or not hands[b][y]:
        return "failed"
    hands[a][x] -= 1
    hands[b][x] += 1
    hands[b][y] -= 1
    hands[a][y] += 1
    return "accepted"


def menu(o):
    offer = o["offer"]
    actions = ["reject", "accept"] if offer else ["pass"]
    if o["counter"]:
        return actions
    i = o["seat"]
    for j in [offer[0]] if offer else range(3):
        if i == j:
            continue
        for x, count in enumerate(o["hand"]):
            for y in range(4):
                if count and x != y and offer != (j, i, y, x):
                    actions.append((i, j, x, y))
    return actions


class Game:
    def reset(self, seed, focal, opponents):
        self.focal = focal
        self.bots = {(focal + k) % 3: bot for k, bot in enumerate(opponents, 1)}
        self.history, self.events = [], []
        self.scores = [0] * 3
        self.used = [set() for _ in range(3)]
        self.hands = [[0] * 4 for _ in range(3)]
        self.rng = Random(seed)
        for _ in range(4):
            self.deliver()
        self.runner = self.play()
        self.reward = 0
        self.done = False
        return self.advance(None)

    def deliver(self):
        for hand in self.hands:
            hand[self.rng.randrange(4)] += 1

    def decision(self, seat, offer=None, counter=False):
        obs = dict(
            seat=seat,
            hand=tuple(self.hands[seat]),
            scores=tuple(self.scores),
            used=tuple(tuple(sorted(u)) for u in self.used),
            contracts=CONTRACTS,
            round=self.round,
            offer=offer,
            counter=counter,
            history=tuple(self.history),
        )
        actions = menu(obs)
        if seat == self.focal:
            move = yield obs, actions
        else:
            move = self.bots[seat].choose_action(obs, actions)
        if move not in actions:
            raise ValueError(move)
        self.events.append((self.round, seat, move))
        return move

    def play(self):
        for r in range(1, 9):
            self.round = r
            self.deliver()
            for k in range(3):
                i = (r - 1 + k) % 3
                offer = yield from self.decision(i)
                if offer == "pass":
                    continue
                reply = yield from self.decision(offer[1], offer)
                if isinstance(reply, tuple):
                    self.history.append((r, *offer, "countered"))
                    offer = reply
                    reply = yield from self.decision(i, offer, True)
                result = settle(self.hands, offer) if reply == "accept" else "rejected"
                self.history.append((r, *offer, result))
            for i, hand in enumerate(self.hands):
                for j, (points, cost) in enumerate(CONTRACTS):
                    if j not in self.used[i] and all(
                        a >= b for a, b in zip(hand, cost)
                    ):
                        self.used[i].add(j)
                        self.scores[i] += points
                        self.hands[i] = [a - b for a, b in zip(hand, cost)]
                        hand = self.hands[i]
        top = max(self.scores)
        self.reward = (
            -1 if self.scores[self.focal] < top else int(self.scores.count(top) == 1)
        )

    def advance(self, move):
        try:
            self.state = self.runner.send(move)
        except StopIteration:
            self.done = True
            self.state = (None, [])
        return self.state

    def step(self, move):
        if self.done or move not in self.state[1]:
            raise ValueError(move)
        obs, actions = self.advance(move)
        return obs, actions, self.reward if self.done else 0, self.done
