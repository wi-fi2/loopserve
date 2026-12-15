"""The baseline: Hugging Face ``generate`` with static batching.

A batch of prompts is left-padded to the longest, generated together for as many steps as the
longest request needs, and returned together. A request's token *i* is timestamped at the step
that produced it, as if the batch were streamed, which is the most favourable reading of static
batching. Prefixes are not reused across calls: each step of an agent trajectory re-runs its whole
prompt.
"""

from __future__ import annotations

import time

import torch

from .engine import device_sync


class HFRunner:
    def __init__(self, model_path: str, device: torch.device, dtype: torch.dtype, on_step=None):
        import transformers
        from transformers import AutoModelForCausalLM, GenerationConfig

        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"  # renamed in 4.56
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **{dtype_kw: dtype}, attn_implementation="sdpa")
        self.model = self.model.to(device).eval()
        self.device = device
        self.pad_id = 0
        self._gen_config = GenerationConfig
        self.on_step = on_step

    def _processor(self, times: list[float]):
        from transformers import LogitsProcessor

        device, on_step = self.device, self.on_step

        class Timestamp(LogitsProcessor):
            def __call__(self, input_ids, scores):
                device_sync(device)
                times.append(time.perf_counter())
                if on_step is not None:
                    on_step()
                return scores

        return Timestamp()

    @torch.inference_mode()
    def generate_batch(self, prompts: list[list[int]], max_new: list[int]) -> tuple[list[list[int]], list[float]]:
        """Greedy-generate a static batch. Returns each request's new tokens and the time of every step."""
        width = max(len(p) for p in prompts)
        ids = torch.full((len(prompts), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(prompts), width), dtype=torch.long)
        for i, p in enumerate(prompts):
            ids[i, width - len(p) :] = torch.tensor(p)
            mask[i, width - len(p) :] = 1
        n = max(max_new)
        times: list[float] = []
        cfg = self._gen_config(max_new_tokens=n, do_sample=False, pad_token_id=self.pad_id, eos_token_id=None, repetition_penalty=1.0)
        out = self.model.generate(
            input_ids=ids.to(self.device),
            attention_mask=mask.to(self.device),
            generation_config=cfg,
            logits_processor=[self._processor(times)],
        )
        new = out[:, width:].tolist()
        return [row[:m] for row, m in zip(new, max_new)], times
