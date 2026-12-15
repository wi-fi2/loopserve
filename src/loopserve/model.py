"""A hand-written Qwen2 forward pass that reads and writes a paged KV cache.

Every forward call takes a flat list of new tokens from one or more sequences. Each new token's
key and value are written to the cache slot its block table names; then each sequence's whole
context is gathered back from the cache through its block table and attended to with PyTorch's
``scaled_dot_product_attention``. There is no custom kernel: the gather is an ordinary indexing
op, and its cost is one of the things the benchmark measures.

Module names mirror the Hugging Face checkpoint, so its ``state_dict`` loads directly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig


@dataclass
class AttnBatch:
    """Where each new token goes in the cache, and what each sequence attends to."""

    positions: torch.Tensor  # [T] absolute position of each new token
    slot_mapping: torch.Tensor  # [T] flat cache slot each new token's K/V is written to
    kv_slots: torch.Tensor  # [B, L] flat cache slots of each sequence's context, padded
    q_index: torch.Tensor  # [B, Q] index into the T new tokens, padded with 0
    q_valid: torch.Tensor  # [B, Q] False on padding
    mask: torch.Tensor  # [B, 1, Q, L] True where a query may attend to a key
    last_index: torch.Tensor  # [B] index into T of each sequence's last new token


def make_attn_batch(
    block_tables: list[list[int]], starts: list[int], ends: list[int], block_size: int, device: torch.device
) -> AttnBatch:
    """Build the batch metadata for sequences whose tokens ``starts[i]:ends[i]`` are new this step.

    Tokens before ``starts[i]`` must already be in the cache. ``block_tables[i]`` must cover
    ``ends[i]`` tokens.
    """
    b = len(block_tables)
    max_blocks = max(len(t) for t in block_tables)
    bt = torch.zeros(b, max_blocks, dtype=torch.long)
    for i, t in enumerate(block_tables):
        bt[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    starts_t = torch.tensor(starts, dtype=torch.long)
    ends_t = torch.tensor(ends, dtype=torch.long)
    n_new = ends_t - starts_t
    if (n_new <= 0).any():
        raise ValueError("every sequence needs at least one new token")
    if (ends_t > torch.tensor([len(t) for t in block_tables]) * block_size).any():
        raise ValueError("block table too short for the context")
    q_len, kv_len = int(n_new.max()), int(ends_t.max())

    bt, starts_t, ends_t, n_new = (x.to(device) for x in (bt, starts_t, ends_t, n_new))
    kv_slots = (bt[:, :, None] * block_size + torch.arange(block_size, device=device)).reshape(b, -1)[:, :kv_len]
    ar_q = torch.arange(q_len, device=device)
    q_pos = starts_t[:, None] + ar_q  # [B, Q]
    q_valid = q_pos < ends_t[:, None]
    q_pos = torch.where(q_valid, q_pos, torch.zeros_like(q_pos))
    kv_pos = torch.arange(kv_len, device=device)
    mask = (kv_pos[None, None, :] <= q_pos[:, :, None]) & (kv_pos[None, None, :] < ends_t[:, None, None])
    offsets = torch.cumsum(n_new, 0) - n_new
    q_index = torch.where(q_valid, offsets[:, None] + ar_q, torch.zeros_like(q_pos))
    return AttnBatch(
        positions=q_pos[q_valid],
        slot_mapping=kv_slots.gather(1, q_pos)[q_valid],
        kv_slots=kv_slots,
        q_index=q_index,
        q_valid=q_valid,
        mask=mask[:, None],
        last_index=offsets + n_new - 1,
    )


class KVCache:
    """One flat pool of cache slots per layer: ``num_blocks * block_size`` token slots."""

    def __init__(self, cfg: ModelConfig, num_blocks: int, block_size: int, dtype: torch.dtype, device: torch.device):
        shape = (cfg.num_layers, num_blocks * block_size, cfg.num_kv_heads, cfg.head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.num_blocks, self.block_size = num_blocks, block_size

    @property
    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        h, kvh, d = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, h * d, bias=cfg.qkv_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, kvh * d, bias=cfg.qkv_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, kvh * d, bias=cfg.qkv_bias)
        self.o_proj = nn.Linear(h * d, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin, batch: AttnBatch, k_cache: torch.Tensor, v_cache: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        h, kvh, d = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        groups = h // kvh
        t = x.shape[0]
        q = self.q_proj(x).view(t, h, d)
        k = self.k_proj(x).view(t, kvh, d)
        v = self.v_proj(x).view(t, kvh, d)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin

        k_cache.index_copy_(0, batch.slot_mapping, k)
        v_cache.index_copy_(0, batch.slot_mapping, v)
        keys = k_cache[batch.kv_slots].transpose(1, 2)  # [B, kvh, L, d]  <- the paged gather
        values = v_cache[batch.kv_slots].transpose(1, 2)

        b, q_len = batch.q_index.shape
        qb = q[batch.q_index]  # [B, Q, h, d]
        if q_len == 1:
            # Decode: fold the query heads that share a KV head into the query axis, so the
            # gathered keys and values are used as they are, without repeating them per head.
            qb = qb.view(b, kvh, groups, d)
            out = F.scaled_dot_product_attention(qb, keys, values, attn_mask=batch.mask)
            out = out.reshape(b, 1, h * d)
        else:
            qb = qb.transpose(1, 2)
            keys = keys.repeat_interleave(groups, dim=1)
            values = values.repeat_interleave(groups, dim=1)
            out = F.scaled_dot_product_attention(qb, keys, values, attn_mask=batch.mask)
            out = out.transpose(1, 2).reshape(b, q_len, h * d)
        return self.o_proj(out[batch.q_valid])


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class Qwen2(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.set_rope_tables(torch.device("cpu"))

    def set_rope_tables(self, device: torch.device) -> None:
        """cos/sin per position, kept in float32 whatever the model dtype (as Hugging Face computes them)."""
        cfg = self.cfg
        ar = torch.arange(0, cfg.head_dim, 2, dtype=torch.float, device="cpu")
        inv_freq = 1.0 / (cfg.rope_theta ** (ar / cfg.head_dim))
        freqs = torch.arange(cfg.max_position, dtype=torch.float, device="cpu")[:, None] * inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        self.rope_cos, self.rope_sin = emb.cos().to(device), emb.sin().to(device)

    def to_device(self, device: torch.device, dtype: torch.dtype) -> Qwen2:
        self.to(device=device, dtype=dtype)
        self.set_rope_tables(device)
        return self.eval()

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, batch: AttnBatch, cache: KVCache) -> torch.Tensor:
        """Run the new tokens ``input_ids`` [T] and return each sequence's next-token logits [B, V]."""
        x = self.model.embed_tokens(input_ids)
        cos = self.rope_cos[batch.positions].to(x.dtype)[:, None, :]
        sin = self.rope_sin[batch.positions].to(x.dtype)[:, None, :]
        for i, layer in enumerate(self.model.layers):
            x = x + layer.self_attn(layer.input_layernorm(x), cos, sin, batch, cache.k[i], cache.v[i])
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        x = self.model.norm(x[batch.last_index])
        return self.lm_head(x).float()


def resolve_model_path(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.safetensors", "*.txt"]
    try:  # a cached copy needs no network round trip
        return Path(snapshot_download(name_or_path, allow_patterns=patterns, local_files_only=True))
    except Exception:
        return Path(snapshot_download(name_or_path, allow_patterns=patterns))


def load_model(name_or_path: str, dtype: torch.dtype, device: torch.device) -> Qwen2:
    """Load a Qwen2-architecture checkpoint (safetensors) into the hand-written model."""
    from safetensors.torch import load_file

    path = resolve_model_path(name_or_path)
    cfg = ModelConfig.from_dict(json.loads((path / "config.json").read_text()))
    with torch.device("meta"):
        model = Qwen2(cfg)
    state = {}
    for f in sorted(path.glob("*.safetensors")):
        state.update(load_file(f))
    if cfg.tie_word_embeddings:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    model.load_state_dict(state, strict=True, assign=True)
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    return model.to_device(device, dtype)
