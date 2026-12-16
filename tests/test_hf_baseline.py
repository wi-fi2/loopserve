"""The HF baseline must produce the requested number of tokens whatever the checkpoint's EOS is."""

import torch
from transformers import GenerationConfig

from loopserve.hf_baseline import HFRunner


def test_checkpoint_eos_does_not_stop_the_baseline(tiny_pair, tmp_path):
    hf, _ = tiny_pair
    prompt = list(range(100, 140))
    ref = hf.generate(torch.tensor([prompt]), max_new_tokens=12, min_new_tokens=12, do_sample=False, pad_token_id=0)[0, 40:].tolist()
    hf.save_pretrained(tmp_path)
    # The checkpoint says to stop at the 4th greedy token and to sample with a repetition penalty;
    # transformers merges these into an explicit GenerationConfig whose eos_token_id is None.
    ckpt = GenerationConfig(eos_token_id=ref[3], pad_token_id=0, do_sample=True, temperature=0.7, repetition_penalty=1.3)
    ckpt.save_pretrained(tmp_path)
    runner = HFRunner(str(tmp_path), torch.device("cpu"), torch.float32)

    outs, times = runner.generate_batch([prompt], [12])
    assert outs[0] == ref and len(times) == 12
    outs, times = runner.generate_batch([prompt, list(range(300, 333))], [12, 7])
    assert outs[0] == ref and len(outs[1]) == 7 and len(times) == 12

    eff = runner.generation_settings(12)
    assert eff["eos_token_id"] is None and eff["do_sample"] is False and eff["repetition_penalty"] == 1.0
    assert runner.checkpoint_generation_config["eos_token_id"] == ref[3]
