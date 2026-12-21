import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("peft"), "optional model dependencies")
class AdapterTest(unittest.TestCase):
    def test_update(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from train import attach, update

        torch.manual_seed(42)
        config = Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        )
        model = attach(Qwen3ForCausalLM(config))

        class Tiny:
            def logp(self, obs, actions):
                return model(torch.tensor([obs])).logits[0, -1, actions].log_softmax(0)

        policy = Tiny()
        obs, actions = [2, 3, 4], [5, 6]
        before = policy.logp(obs, actions).exp().detach()
        games = [(r, [(obs, actions, m)]) for r, m in [(1, 5), (-1, 6)]]
        update(policy, torch.optim.SGD(model.parameters(), lr=0.1), games, True)
        self.assertTrue(
            any(
                "lora_" in n and p.grad is not None and p.grad.abs().sum() > 0
                for n, p in model.named_parameters()
            )
        )
        self.assertGreater(policy.logp(obs, actions).exp()[0], before[0])
