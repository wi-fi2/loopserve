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
    kv_blocks: torch.Tensor  # [B * max_blocks] each sequence's block table, padded with block 0
    q_index: torch.Tensor  # [B, Q] index into the T new tokens, padded with 0
    out_index: torch.Tensor | None  # [T] rows of the flattened [B*Q] output that are real tokens; None if all are
    mask: torch.Tensor  # [B, 1, Q, max_blocks * block_size] True where a query may attend to a key
    last_index: torch.Tensor  # [B] index into T of each sequence's last new token
    block_size: int


def make_attn_batch(
    block_tables: list[list[int]], starts: list[int], ends: list[int], block_size: int, device: torch.device
) -> AttnBatch:
    """Build the batch metadata for sequences whose tokens ``starts[i]:ends[i]`` are new this step.

    Tokens before ``starts[i]`` must already be in the cache. ``block_tables[i]`` must cover
    ``ends[i]`` tokens. The index arithmetic runs on the CPU and reaches the device in one copy:
    data-dependent indexing on the device (boolean masks) would stall it once per layer.
    """
    b = len(block_tables)
    n_new = [e - s for s, e in zip(starts, ends)]
    if min(n_new) <= 0:
        raise ValueError("every sequence needs at least one new token")
    if any(e > len(t) * block_size for t, e in zip(block_tables, ends)):
        raise ValueError("block table too short for the context")
    q_len = max(n_new)
    max_blocks = max(len(t) for t in block_tables)
    bt = torch.tensor([t + [0] * (max_blocks - len(t)) for t in block_tables], dtype=torch.long)
    starts_t, ends_t, n_t = (torch.tensor(x, dtype=torch.long) for x in (starts, ends, n_new))

    ar_q = torch.arange(q_len)
    q_pos = starts_t[:, None] + ar_q  # [B, Q]
    q_valid = q_pos < ends_t[:, None]
    q_pos = torch.where(q_valid, q_pos, 0)
    offsets = torch.cumsum(n_t, 0) - n_t
    q_index = torch.where(q_valid, offsets[:, None] + ar_q, 0)
    out_index = q_valid.flatten().nonzero().squeeze(1)
    positions = q_pos.flatten()[out_index]
    seq_of_token = torch.arange(b).repeat_interleave(n_t)
    slot_mapping = bt[seq_of_token, positions // block_size] * block_size + positions % block_size
    last_index = offsets + n_t - 1

    parts = [bt.flatten(), ends_t, q_pos.flatten(), q_index.flatten(), positions, slot_mapping, out_index, last_index]
    packed = torch.cat(parts).to(device)
    bt, ends_t, q_pos, q_index, positions, slot_mapping, out_index, last_index = packed.split([p.numel() for p in parts])
    bt, q_pos, q_index = bt.view(b, max_blocks), q_pos.view(b, q_len), q_index.view(b, q_len)

    kv_pos = torch.arange(max_blocks * block_size, device=device)
    mask = (kv_pos[None, None, :] <= q_pos[:, :, None]) & (kv_pos[None, None, :] < ends_t[:, None, None])
    return AttnBatch(
        positions=positions,
        slot_mapping=slot_mapping,
        kv_blocks=bt.flatten(),
        q_index=q_index,
        out_index=None if out_index.numel() == b * q_len else out_index,
        mask=mask[:, None],
        last_index=last_index,
        block_size=block_size,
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
        # The paged gather: whole blocks, by block table. index_select, not k_cache[slots]: on an M1
        # (MPS), per-token advanced indexing made paged decode attention 1.32-3.50x slower
        # (`loopserve bench gather`, results/m1/gather.json).
        b, q_len = batch.q_index.shape
        bs = batch.block_size
        keys = k_cache.view(-1, bs, kvh, d).index_select(0, batch.kv_blocks).view(b, -1, kvh, d).transpose(1, 2)
        values = v_cache.view(-1, bs, kvh, d).index_select(0, batch.kv_blocks).view(b, -1, kvh, d).transpose(1, 2)

        qb = q[batch.q_index]  # [B, Q, h, d]
        if q_len == 1:
            # Decode: fold the query heads that share a KV head into the query axis, so the
            # gathered keys and values are used as they are, without repeating them per head.
            qb = qb.view(b, kvh, groups, d)
            out = F.scaled_dot_product_attention(qb, keys, values, attn_mask=batch.mask)
            out = out.reshape(b, h * d)
        else:
            qb = qb.transpose(1, 2)
            keys = keys.repeat_interleave(groups, dim=1)
            values = values.repeat_interleave(groups, dim=1)
            out = F.scaled_dot_product_attention(qb, keys, values, attn_mask=batch.mask)
            out = out.transpose(1, 2).reshape(b * q_len, h * d)
            if batch.out_index is not None:
                out = out.index_select(0, batch.out_index)
        return self.o_proj(out)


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
