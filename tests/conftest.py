import pytest
import torch

from loopserve.config import ModelConfig, tiny_config_dict
from loopserve.model import Qwen2


@pytest.fixture(scope="session")
def tiny_pair():
    """A random-weight Hugging Face Qwen2 and the hand-written model holding the same weights."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    d = tiny_config_dict()
    hf = Qwen2ForCausalLM(Qwen2Config(**d)).eval()
    with torch.no_grad():  # larger weights than the default init, so greedy outputs are not one repeated token
        for name, p in hf.named_parameters():
            if p.dim() > 1:
                p.normal_(0, 0.2)
            elif name.endswith("bias"):
                p.normal_(0, 0.5)
    ours = Qwen2(ModelConfig.from_dict(d))
    ours.load_state_dict(hf.state_dict())
    ours.lm_head.weight = ours.model.embed_tokens.weight
    return hf, ours.to_device(torch.device("cpu"), torch.float32)


@pytest.fixture
def tiny_model(tiny_pair):
    return tiny_pair[1]
