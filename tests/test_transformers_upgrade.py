"""Small-model upgrade checks on CPU or one CUDA GPU; no model downloads or external services required."""

import os
import tempfile
import unittest
from types import SimpleNamespace

import torch
from transformers import AutoConfig, AutoModelForCausalLM, LogitsProcessorList, TopKLogitsWarper

from safe_rlhf.models import AutoModelForScore
from src.llm_env import TextGenEnv
from src.mara_generator import MARAGenerator
from src.SAC import DistriDiscreteSAC


torch.set_num_threads(1)
DEVICE = torch.device(os.environ.get("MARA_TEST_DEVICE", "cpu"))
MODEL_DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32


def tiny_config(model_type):
    options = dict(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        head_dim=8, pad_token_id=0, bos_token_id=1, eos_token_id=31,
        attn_implementation="eager",
    )
    if model_type in {'gpt2', 'gptj'}:
        options.update(n_embd=16, n_layer=1, n_head=2, n_positions=32, rotary_dim=8)
    if model_type == 'bloom':
        options.update(n_layer=1, n_head=2)
    if model_type == 'gpt_neo':
        options.update(num_layers=1, attention_types=[[['global'], 1]])
    if model_type == 'opt':
        options.update(ffn_dim=32, word_embed_proj_dim=16)
    return AutoConfig.for_model(model_type, **options)


class ScoreModelTests(unittest.TestCase):
    def test_score_models_forward_backward_and_checkpoint_roundtrip(self):
        inputs = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], device=DEVICE)
        mask = inputs.ne(0)
        for model_type in (
            'bloom', 'gemma', 'gpt_neo', 'gpt_neox', 'gpt2', 'gptj',
            'llama', 'mistral', 'opt', 'phi', 'qwen2',
        ):
            with self.subTest(model_type=model_type):
                torch.manual_seed(7)
                model = AutoModelForScore.from_config(tiny_config(model_type)).to(device=DEVICE, dtype=MODEL_DTYPE).eval()
                output = model(input_ids=inputs, attention_mask=mask, return_dict=True)
                self.assertEqual(output.scores.shape, (2, 4, 1))
                torch.testing.assert_close(output.end_index, torch.tensor([3, 2], device=DEVICE))
                torch.testing.assert_close(output.end_scores, output.scores[torch.arange(2, device=DEVICE), [3, 2]])
                self.assertTrue(torch.isfinite(output.end_scores).all())
                output.end_scores.sum().backward()
                self.assertIsNotNone(model.score_head.weight.grad)
                with tempfile.TemporaryDirectory() as path:
                    model.save_pretrained(path)
                    restored = AutoModelForScore.from_pretrained(path, attn_implementation='eager').to(device=DEVICE, dtype=MODEL_DTYPE).eval()
                    for key, value in model.state_dict().items():
                        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
                    with torch.no_grad():
                        actual = restored(input_ids=inputs, attention_mask=mask, return_dict=True)
                    torch.testing.assert_close(actual.end_scores, output.end_scores)


class CandidateCacheTests(unittest.TestCase):
    def make_generator(self, owner, model_type):
        instance = owner.__new__(owner)
        instance.policy_model = AutoModelForCausalLM.from_config(tiny_config(model_type)).to(device=DEVICE, dtype=MODEL_DTYPE).eval()
        instance.policy_model_device = DEVICE
        instance.policy_tokenizer = SimpleNamespace(eos_token_id=31)
        instance.args = SimpleNamespace(reverse_choice=False)
        instance.logits_wraper = LogitsProcessorList([TopKLogitsWarper(3)])
        instance.max_new_token = 8
        instance.new_token_cnt = 0
        instance.gen_info = {'gen_token_cnt': 0}
        return instance

    def check_candidates(self, instance, prefix, parent, tokens, outputs):
        # Each candidate must match a full, independent forward of prefix + token.
        self.assertEqual(parent.cache.get_seq_length(), prefix.shape[1])
        for token, output in zip(tokens, outputs):
            self.assertEqual(output.cache.get_seq_length(), prefix.shape[1] + 1)
            reference = instance.policy_model(
                input_ids=torch.cat([prefix, token.to(DEVICE)], dim=1),
                use_cache=False, output_hidden_states=True,
            )
            torch.testing.assert_close(output.logits[:, -1], reference.logits[:, -1])
            torch.testing.assert_close(output.hidden_states[-1][:, -1], reference.hidden_states[-1][:, -1])

    @torch.no_grad()
    def test_parallel_candidates_and_accepted_next_step(self):
        for owner in (TextGenEnv, MARAGenerator):
            for model_type in ('llama', 'mistral'):
                for version in ('v0', 'v1'):
                    with self.subTest(owner=owner.__name__, model=model_type, version=version):
                        instance = self.make_generator(owner, model_type)
                        prefix = torch.tensor([[1, 2, 3]], device=DEVICE)
                        parent = instance.policy_model(input_ids=prefix, output_hidden_states=True)
                        rank = getattr(instance, 'rank_topk_ouputs_' + version)
                        _, tokens, _, outputs = rank(prefix, parent)
                        self.check_candidates(instance, prefix, parent, tokens, outputs)
                        prefix = torch.cat([prefix, tokens[1].to(DEVICE)], dim=1)
                        parent = outputs[1]
                        _, tokens, _, outputs = rank(prefix, parent)
                        self.check_candidates(instance, prefix, parent, tokens, outputs)

    @torch.no_grad()
    def test_serial_rejection_preserves_parent_cache(self):
        for model_type in ('llama', 'mistral'):
            with self.subTest(model=model_type):
                instance = self.make_generator(MARAGenerator, model_type)
                prefix = torch.tensor([[1, 2, 3]], device=DEVICE)
                parent = instance.policy_model(input_ids=prefix, output_hidden_states=True)
                instance.is_new_token = True
                _, candidates = instance.rank_topk_ouputs_serial(prefix, parent)
                instance.is_new_token = False
                outputs = [instance.rank_topk_ouputs_serial(prefix, parent)[1] for _ in candidates]
                tokens = [torch.tensor([[token]]) for token in candidates]
                self.check_candidates(instance, prefix, parent, tokens, outputs)

    @torch.no_grad()
    def test_single_token_transfer_and_generate(self):
        for owner in (TextGenEnv, MARAGenerator):
            instance = self.make_generator(owner, 'llama')
            prefix = torch.tensor([[1, 2, 3]], device=DEVICE)
            parent = instance.policy_model(input_ids=prefix)
            joined, output = instance.one_step_transfer(prefix, parent.cache, torch.tensor([[4]]))
            reference = instance.policy_model(input_ids=joined, use_cache=False)
            torch.testing.assert_close(output.logits[:, -1], reference.logits[:, -1])
            generated = instance.policy_model.generate(
                prefix, attention_mask=torch.ones_like(prefix), do_sample=False,
                min_new_tokens=2, max_new_tokens=2,
            )
            self.assertEqual(generated.shape, (1, 5))


class ActorTrainingTests(unittest.TestCase):
    def test_optimizer_step_and_actor_reload(self):
        torch.manual_seed(7)
        args = SimpleNamespace(
            hidden_dim=16, batch_size=4, update_time=1, gamma=0.99, alpha=0.01,
            lr_actor=0.0003, lr_critic=0.0003, lr_alpha=0.0003,
            max_grad_norm=0.5, target_entropy_type='log', target_entropy_factor=0.6,
            replace_tau=0.005, accumulated_step=1,
        )
        agent = DistriDiscreteSAC(args, 16, 2, is_learner=True, device=DEVICE)
        policy = AutoModelForCausalLM.from_config(tiny_config('llama')).to(device=DEVICE, dtype=MODEL_DTYPE).eval()
        with torch.no_grad():
            states = policy(
                input_ids=torch.tensor([[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]], device=DEVICE),
                output_hidden_states=True,
            ).hidden_states[-1][:, -1].cpu().numpy()
        # Exercise the actual SAC optimizers with local tiny-model states.
        batch = (states, [0, 1, 0, 1], [0.1, -0.2, 0.3, -0.4], states, [0, 0, 1, 1])
        buffer = SimpleNamespace(sample=lambda size: batch)
        metrics = []
        before = {key: value.clone() for key, value in agent.actor_net.state_dict().items()}
        agent.update(buffer, SimpleNamespace(log=metrics.append))
        self.assertEqual(agent.training_step, 1)
        self.assertTrue(any(not torch.equal(before[key], value) for key, value in agent.actor_net.state_dict().items()))
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in metrics[0].values()))
        with tempfile.TemporaryDirectory() as path:
            agent.save(path, 1)
            restored = DistriDiscreteSAC(args, 16, 2, device=DEVICE)
            restored.load_actor(os.path.join(path, 'trained_model', 'actor_1.pth'))
            probe = torch.as_tensor(states, device=DEVICE, dtype=torch.float32)
            with torch.no_grad():
                torch.testing.assert_close(restored.actor_net(probe), agent.actor_net(probe))


if __name__ == '__main__':
    unittest.main()
