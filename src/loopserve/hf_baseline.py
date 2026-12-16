"""The baseline: Hugging Face ``generate`` with static batching.

A batch of prompts is left-padded to the longest, generated together for as many steps as the
longest request needs, and returned together. A request's token *i* is timestamped at the step
that produced it, as if the batch were streamed, which is the most favourable reading of static
batching. Prefixes are not reused across calls: each step of an agent trajectory re-runs its whole
prompt.

EOS never ends a request: every engine produces exactly the output lengths the trace asks for.
Passing ``eos_token_id=None`` to ``generate`` is not enough, because transformers treats ``None`` as
"unset" and fills it in from the checkpoint's ``generation_config.json`` (checked on 5.20.2 and
5.27.1). The runner therefore replaces the model's generation config with one that has no EOS, and
``generate_batch`` checks the lengths it got.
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
        self.checkpoint_generation_config = self.model.generation_config.to_diff_dict()
        # Drop the checkpoint's defaults (EOS ids, sampling settings, repetition penalty), so that
        # nothing generate() merges in can stop a request early or change greedy decoding.
        self.model.generation_config = GenerationConfig(pad_token_id=self.pad_id, eos_token_id=None)
        self._gen_config = GenerationConfig
        self.on_step = on_step

    def generation_settings(self, max_new_tokens: int = 1) -> dict:
        """The settings generate() actually runs with, after merging, for the result file."""
        cfg = self._config(max_new_tokens)
        try:
            merged, _ = self.model._prepare_generation_config(cfg)  # private API: best effort
        except Exception:  # the signature changes between transformers versions
            merged = cfg
        keys = ("do_sample", "num_beams", "repetition_penalty", "temperature", "top_k", "top_p", "eos_token_id", "pad_token_id")
        return {k: getattr(merged, k, None) for k in keys}

    def _config(self, n: int):
        return self._gen_config(max_new_tokens=n, do_sample=False, pad_token_id=self.pad_id, eos_token_id=None, repetition_penalty=1.0)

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
        out = self.model.generate(
            input_ids=ids.to(self.device),
            attention_mask=mask.to(self.device),
            generation_config=self._config(n),
            logits_processor=[self._processor(times)],
        )
        new = out[:, width:].tolist()
        if len(times) != n or out.shape[1] - width != n:
            raise RuntimeError(f"generate stopped early: asked for {n} tokens, got {out.shape[1] - width} ({len(times)} steps)")
        return [row[:m] for row, m in zip(new, max_new)], times
