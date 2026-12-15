"""KV block allocator with reference counts.

The KV cache is a pool of fixed-size blocks. A sequence owns a *block table*: the list of block ids
that hold its tokens, in order. A block can be shared, by several sequences with a common prefix and
by the prefix cache, so each block carries a reference count and returns to the free list when the
count reaches zero. Only full blocks are ever shared, and a full block is never written again, so no
copy-on-write is needed.
"""

from __future__ import annotations

from collections import deque


class OutOfBlocks(RuntimeError):
    pass


class BlockAllocator:
    def __init__(self, num_blocks: int):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        self.num_blocks = num_blocks
        self.ref = [0] * num_blocks
        self._free: deque[int] = deque(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - len(self._free)

    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocks("no free KV blocks")
        block = self._free.popleft()
        assert self.ref[block] == 0
        self.ref[block] = 1
        return block

    def incref(self, block: int) -> None:
        if self.ref[block] <= 0:
            raise ValueError(f"incref on free block {block}")
        self.ref[block] += 1

    def decref(self, block: int) -> bool:
        """Drop one reference; return True if the block went back to the free list."""
        if self.ref[block] <= 0:
            raise ValueError(f"decref on free block {block}")
        self.ref[block] -= 1
        if self.ref[block] == 0:
            self._free.append(block)
            return True
        return False

    def check(self) -> None:
        """Assert the free list and the reference counts agree (used by tests)."""
        free = set(self._free)
        assert len(free) == len(self._free), "block on the free list twice"
        for b, r in enumerate(self.ref):
            assert r >= 0
            assert (r == 0) == (b in free), f"block {b}: ref {r}, free {b in free}"


def blocks_needed(num_tokens: int, block_size: int) -> int:
    return -(-num_tokens // block_size)
