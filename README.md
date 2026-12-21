# Three Ports

Does RL after imitation improve Qwen's trading against scripted opponents? **The smoke test showed no score improvement.** The RL checkpoint passed on all 48 turns and rejected every incoming offer. One training batch and one evaluation seed are enough to exercise the pipeline but cannot establish a performance trend.

## Reproduce

From the repository root with Python 3.12, the CPU path uses only the standard library.

```sh
python3 -m unittest -v
python3 evaluate.py --seeds 100
python3 replay.py results/replay.jsonl 1
```

The optional adapter test skips without PEFT. For the completed Mac GPU smoke run, use the following commands. The first model run downloads public weights from Hugging Face.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-model.txt
.venv/bin/python -m unittest -v
.venv/bin/python train.py --size 0.6B --device mps --sft 1 --steps 1 --batch 4 --seeds 1
```

A larger CUDA experiment, still unrun, can use the same environment with CUDA-enabled PyTorch.

```sh
.venv/bin/python train.py --size 1.7B --device cuda --sft 100 --steps 50 --batch 8 --seeds 100 --out runs/main
```

Use a fresh output directory to preserve previous runs. CPU summaries and one-game-per-line traces go to runs/cpu. Model outputs default to runs/model, including adapters and training JSONL with [observation, menu, move] triples and terminal rewards. Replay accepts any evaluation JSONL and a one-based line number. It reconstructs deliveries, feeds recorded focal moves, and checks every event, trade and result. The results directory contains the completed summaries and one example trace.

## Completed runs

Each cell reports **wins / first-place ties / losses**, mean focal score minus best opponent score, then total settled / failed focal trades. A failed trade is an accepted proposal with insufficient cargo. Rejections are separate. Each scripted cell covers 300 games, each model cell three.

| Policy | Familiar W/T/L | Margin | Settled/failed | Held-out W/T/L | Margin | Settled/failed |
|---|---:|---:|---:|---:|---:|---:|
| Random | 23/32/245 | -2.89 | 862/633 | 28/26/246 | -2.76 | 947/620 |
| Greedy | 76/52/172 | -1.22 | 483/0 | 64/60/176 | -1.17 | 597/0 |
| Teacher | 73/51/176 | -1.19 | 417/0 | 73/65/162 | -0.94 | 516/0 |
| Qwen3-0.6B frozen | 0/2/1 | -2.00 | 0/0 | 1/1/1 | -0.67 | 0/0 |
| + SFT | 0/2/1 | -2.00 | 0/0 | 1/1/1 | -0.67 | 0/0 |
| + SFT + RL | 0/2/1 | -2.00 | 0/0 | 1/1/1 | -0.67 | 0/0 |

Compare checkpoints within the same seed set. Frozen and SFT each initiated one unsuccessful offer. RL removed that offer without changing any final scores. The teacher beat random in both groups, but greedy won three more familiar games.

## Rules and protocol

Ports 0–2 start with four independent uniform cargo draws each. Cargo IDs 0–3 mean tea, silk, salt and clay. Each round adds one draw per port before the first turn. Round one starts at port 0 and the starter advances clockwise each round. Each port initiates once or passes. A proposal [sender, recipient, give, request] exchanges one unit each way. Recipients may reject, accept or counter once. Settlement checks both hands before changing either. A player can attempt acceptance even if short of cargo.

At each round end, scan the following list once per port from left to right, spending cargo immediately for every affordable unused contract. The pairs give points and cost in cargo ID order.

```text
0  5 [2,1,0,1]    1  4 [0,2,1,0]    2  4 [1,0,2,0]
3  3 [0,0,1,2]    4  2 [1,0,0,1]    5  2 [0,1,1,0]
```

Game.reset(seed, focal, opponents) returns observation and menu. Game.step(move) runs to the next focal decision and returns observation, menu, reward and done. Rewards are zero until round eight, then +1 for sole first, 0 for shared first and -1 otherwise.

Greedy values immediate contracts and discounts incomplete ones by missing units. Scarcity favors acquiring absent cargo and retaining the last unit. The teacher estimates rival demand from remaining contracts and public requests. The adaptive trader favors offers matching recent requests and supplies.

Training uses consecutive seeds from 0, greedy and scarcity only. Evaluation starts at 100000, rotates the focal seat through all ports and reverses opponent order on odd seeds. Held-out games replace scarcity with adaptive. Checkpoints are fixed in advance with no evaluation-based selection.

Qwen uses non-thinking chat prompts with the last four trade events. The tokenizer verifies each legal letter adds exactly one distinct token. Evaluation takes the largest legal logit. Rollouts sample the legal softmax. Rank-8 LoRA adapts the final layer's query and value projections to limit GPU memory. SFT averages teacher negative log likelihood per game. Each RL step recomputes sampled log probabilities without dropout and weights each game's summed negative log likelihood by its reward minus the other games' mean reward, averaging over games. The smoke batch returned [-1, 0, -1, -1]. Torch seed 42, PyTorch 2.16.0 and Qwen revision c1899de289a04d12100db370d81485cdf75e47ca were used. Device and library changes can affect sampling.

## Replay — a winning counteroffer

In familiar game 100054, seat 0 played the teacher (line 163 of runs/cpu/teacher.jsonl). It exchanged tea for silk in round three and tea for clay in round six. By the last decision it trailed port 2 by 11 to 12. Its two salt and one clay could buy nothing.

Port 2 countered with clay for salt. Accepting left one salt and two clay, exactly the unused three-point contract 3. Seat 0 won **14–10–12**. Replaying the same moves and rejecting only that last counter produced **11–10–12**, a loss.
