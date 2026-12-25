from random import Random


class Uniform:
    def __init__(self, seed):
        self.rng = Random(seed)

    def choose_action(self, observation, available_actions):
        return self.rng.choice(available_actions)


def value(hand, o, seat):
    total = 0
    for j, (points, cost) in enumerate(o["contracts"]):
        if j in o["used"][seat]:
            continue
        missing = sum(max(0, b - a) for a, b in zip(hand, cost))
        if not missing:
            total += points
            hand = [a - b for a, b in zip(hand, cost)]
        else:
            total += points * 0.32**missing
    return total



class Passive:
    def choose_action(self, observation, available_actions):
        # just check if "pass" is available, otherwise pick the first action
        if "pass" in available_actions:
            return "pass"
        return "reject"
        

class Trader:
    def __init__(self, kind):
        self.kind = kind

    def choose_action(self, observation, available_actions):
        o = observation
        i, hand = o["seat"], o["hand"]
        before = value(hand, o, i)

        def gain(move):
            if move in ("pass", "reject"):
                return 0
            if move == "accept":
                j, _, y, x = o["offer"]
            else:
                _, j, x, y = move
            if not hand[x]:
                return float("-inf")

            if self.kind == "defensive":
                # compare their score with our score
                if o["scores"][j] > o["scores"][i]:
                    # if the opponent has a higher score, prioritize rejecting offers
                    if move == "accept":
                        return float("-inf")
                    else:
                        return -1  # penalize trades with higher scoring opponents
            
            after = list(hand)
            after[x] -= 1
            after[y] += 1
            score = value(after, o, i) - before
            if self.kind == "scarcity":
                score += 0.4 * ((hand[y] == 0) - (hand[x] == 1))
            if self.kind == "adaptive" and move != "accept":
                for _, sender, _, give, want, _ in o["history"][-9:]:
                    if sender == j:
                        score += 0.22 * ((give == y) + (want == x) - (want == y))
            if self.kind == "teacher":
                # Estimate rival demand from remaining contracts and recent requests.
                demand = [0.0] * 4
                for n, (points, cost) in enumerate(o["contracts"]):
                    if n not in o["used"][j]:
                        for c, units in enumerate(cost):
                            demand[c] += units * points / sum(cost)
                for _, sender, _, give, want, status in o["history"][-6:]:
                    if sender == j and status != "accepted":
                        demand[want] += 1
                        demand[give] -= 0.5
                score -= (0.14 if o["scores"][j] >= o["scores"][i] else 0.07) * (
                    demand[x] - demand[y]
                )
                
            return score

        return max(available_actions, key=gain)
