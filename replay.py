"""Replay a JSONL row from focal moves and check every scripted response."""

import json
import sys
from evaluate import episode


def replay(row):
    decisions = iter(m for _, i, m in row["events"] if i == row["seat"])

    class Recorded:
        def choose_action(self, observation, available_actions):
            move = next(decisions)
            return tuple(move) if isinstance(move, list) else move

    actual, moves = episode(
        Recorded(), row["seed"], row["seat"], "adaptive" in row["opponents"]
    )
    if json.loads(json.dumps(actual)) != row:
        raise ValueError("Transcript mismatch")
    return moves


if __name__ == "__main__":
    with open(sys.argv[1]) as file:
        row = json.loads(file.readlines()[int(sys.argv[2]) - 1])
    for o, _, move in replay(row):
        print(o["round"], o["scores"], o["hand"], o["offer"], "->", move)
    print("Final", row["scores"])
