import argparse
import json
import string
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate import episode, evaluate
from policies import Trader


def render(o, actions):
    state = dict(o, history=o["history"][-4:])
    return (
        "Win by highest score after round 8. Cargo IDs 0-3. Each round end, "
        "automatically buy unused [points,cost vector] contracts in order once each. "
        "Offers and counters are [sender,recipient,give,request], one unit each. "
        "History shows round, offer fields, outcome. Choose one letter.\n"
        + json.dumps(state, separators=(",", ":"))
        + "\n"
        + "\n".join(f"{k} {a}" for k, a in zip(string.ascii_uppercase, actions))
    )


def attach(base):
    return get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            layers_to_transform=[base.config.num_hidden_layers - 1],
            task_type="CAUSAL_LM",
        ),
    ).eval()


class Qwen:
    def __init__(self, size, device):
        name = "Qwen/Qwen3-" + size
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        self.model = (
            AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
        )

    def logp(self, o, actions):
        tok = self.tokenizer
        prompt = tok.apply_chat_template(
            [dict(role="user", content=render(o, actions))],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        labels = string.ascii_uppercase[: len(actions)]
        seqs = tok(
            [prompt] + [prompt + k for k in labels], add_special_tokens=False
        ).input_ids
        ids = seqs[0]
        tokens = [s[-1] for s in seqs[1:]]
        if len(set(tokens)) != len(actions) or any(s[:-1] != ids for s in seqs[1:]):
            raise ValueError(
                "Action letters must be distinct single-token continuations"
            )
        inputs = torch.tensor([ids], device=self.model.device)
        logits = self.model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits
        return logits[0, -1, tokens].float().log_softmax(0)

    @torch.no_grad()
    def choose_action(self, observation, available_actions):
        return available_actions[
            self.logp(observation, available_actions).argmax().item()
        ]

    @torch.no_grad()
    def sample(self, o, actions):
        return actions[torch.multinomial(self.logp(o, actions).exp().cpu(), 1).item()]


def update(policy, opt, games, rl):
    opt.zero_grad()
    total = sum(reward for reward, _ in games)
    for reward, moves in games:
        weight = reward - (total - reward) / (len(games) - 1) if rl else 1 / len(moves)
        if weight:
            for obs, actions, move in moves:
                loss = (
                    -policy.logp(obs, actions)[actions.index(move)]
                    * weight
                    / len(games)
                )
                loss.backward()
    opt.step()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--size", choices=["0.6B", "1.7B"], default="1.7B")
    p.add_argument("--sft", type=int, default=1)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("runs/model"))
    a = p.parse_args()
    if (
        min(a.sft, a.steps, a.seeds) < 1
        or a.batch < 2
        or a.sft + a.batch * a.steps > 100000
    ):
        p.error("Need positive counts, batch >=2 and at most 100000 training games")
    torch.manual_seed(42)
    policy = Qwen(a.size, a.device)
    evaluate(policy, "frozen", a.seeds, a.out)
    policy.model = attach(policy.model)
    seed = 0
    for stage, steps, batch, lr in [
        ("sft", a.sft, 1, 2e-4),
        ("rl", a.steps, a.batch, 5e-5),
    ]:
        rl = stage == "rl"
        opt = torch.optim.AdamW(
            [p for p in policy.model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0,
        )
        with (a.out / f"{stage}-data.jsonl").open("w") as f:
            for step in range(steps):
                games = []
                for _ in range(batch):
                    row, moves = episode(
                        policy if rl else Trader("teacher"), seed, seed % 3, sample=rl
                    )
                    games.append((row["reward"], moves))
                    print(
                        json.dumps(dict(seed=seed, reward=row["reward"], moves=moves)),
                        file=f,
                    )
                    seed += 1
                update(policy, opt, games, rl)
                print(stage, step, [r for r, _ in games], flush=True)
        policy.model.save_pretrained(a.out / stage)
        evaluate(policy, stage, a.seeds, a.out)


if __name__ == "__main__":
    main()
