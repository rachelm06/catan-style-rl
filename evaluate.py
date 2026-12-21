import argparse
import json
from pathlib import Path
from game import Game
from policies import Trader, Uniform


def episode(policy, seed, seat, held=False, sample=False):
    names = ["greedy", "adaptive" if held else "scarcity"]
    if seed % 2:
        names.reverse()
    g = Game()
    o, actions = g.reset(seed, seat, [Trader(n) for n in names])
    moves = []
    while not g.done:
        move = policy.sample(o, actions) if sample else policy.choose_action(o, actions)
        moves.append((o, actions, move))
        o, actions, reward, _ = g.step(move)
    return (
        dict(
            seed=seed,
            seat=seat,
            opponents=names,
            scores=g.scores,
            reward=reward,
            events=g.events,
            trades=g.history,
        ),
        moves,
    )


def evaluate(policy, name, count, out):
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    with (out / f"{name}.jsonl").open("w") as file:
        for held in (False, True):
            totals = dict(wins=0, ties=0, losses=0, margin=0, accepted=0, failed=0)
            for seed in range(100000, 100000 + count):
                for seat in range(3):
                    p = Uniform(seed * 3 + seat) if name == "random" else policy
                    row, _ = episode(p, seed, seat, held)
                    print(json.dumps(row), file=file)
                    totals[{1: "wins", 0: "ties", -1: "losses"}[row["reward"]]] += 1
                    scores = row["scores"].copy()
                    totals["margin"] += scores.pop(seat) - max(scores)
                    for _, a, b, _, _, status in row["trades"]:
                        if seat in (a, b) and status in ("accepted", "failed"):
                            totals[status] += 1
            totals["margin"] /= 3 * count
            results["held" if held else "familiar"] = totals
    (out / f"{name}.json").write_text(json.dumps(results, indent=2))
    print(name, results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("runs/cpu"))
    args = parser.parse_args()
    for kind in ("random", "greedy", "teacher"):
        evaluate(Trader(kind), kind, args.seeds, args.out)
