"""Prefix cache: a radix tree over token blocks, with LRU eviction.

Each node stands for one full KV block and is keyed by that block's tokens, so a path from the root
spells a cached token prefix and names the blocks that hold its keys and values. Edges are exactly
one block long (the tree is not path-compressed); this is the same block-granular matching SGLang's
RadixAttention does with a page size above one.

The tree holds one reference on every block it caches. A block is in use by a running sequence when
its reference count is above one; only leaves that nobody else references can be evicted, least
recently used first.
"""

from __future__ import annotations

import heapq
import itertools

from .blocks import BlockAllocator


class _Node:
    __slots__ = ("key", "block", "children", "parent", "last_used")

    def __init__(self, key: tuple[int, ...], block: int, parent: _Node | None):
        self.key = key
        self.block = block
        self.children: dict[tuple[int, ...], _Node] = {}
        self.parent = parent
        self.last_used = 0


class RadixCache:
    def __init__(self, allocator: BlockAllocator, block_size: int):
        self.allocator = allocator
        self.block_size = block_size
        self.root = _Node((), -1, None)
        self._clock = itertools.count(1)
        self.num_nodes = 0
        self.num_evicted = 0  # blocks returned to the free list by eviction

    def _keys(self, tokens: list[int], n_blocks: int):
        bs = self.block_size
        for i in range(n_blocks):
            yield tuple(tokens[i * bs : (i + 1) * bs])

    def match(self, tokens: list[int]) -> list[int]:
        """Blocks holding the longest cached prefix of ``tokens`` (whole blocks only).

        The caller must take its own reference on each returned block before anything can be evicted.
        """
        node, out, now = self.root, [], next(self._clock)
        for key in self._keys(tokens, len(tokens) // self.block_size):
            child = node.children.get(key)
            if child is None:
                break
            child.last_used = now
            out.append(child.block)
            node = child
        return out

    def insert(self, tokens: list[int], blocks: list[int]) -> int:
        """Cache the full blocks of ``tokens`` held in ``blocks``; return how many were new to the tree.

        Where a block's tokens are already cached under another block id, the tree keeps its own
        copy and the caller's duplicate is left for the caller to release.
        """
        n = min(len(blocks), len(tokens) // self.block_size)
        node, added, now = self.root, 0, next(self._clock)
        for i, key in enumerate(self._keys(tokens, n)):
            child = node.children.get(key)
            if child is None:
                child = _Node(key, blocks[i], node)
                node.children[key] = child
                self.allocator.incref(blocks[i])
                self.num_nodes += 1
                added += 1
            child.last_used = now
            node = child
        return added

    def evictable(self, node: _Node) -> bool:
        return node is not self.root and not node.children and self.allocator.ref[node.block] == 1

    def evict(self, n_blocks: int) -> int:
        """Free up to ``n_blocks`` blocks from unreferenced leaves, least recently used first."""
        heap = [(nd.last_used, id(nd), nd) for nd in self._iter_nodes() if self.evictable(nd)]
        heapq.heapify(heap)
        freed = 0
        while heap and freed < n_blocks:
            _, _, nd = heapq.heappop(heap)
            parent = nd.parent
            del parent.children[nd.key]
            self.num_nodes -= 1
            if self.allocator.decref(nd.block):
                freed += 1
                self.num_evicted += 1
            if self.evictable(parent):
                heapq.heappush(heap, (parent.last_used, id(parent), parent))
        return freed

    def num_evictable_blocks(self) -> int:
        """Blocks that eviction could free now: cached blocks with no reference outside the tree
        and no referenced block below them."""

        # Post-order walk without recursion (paths can be thousands of blocks deep).
        count, pinned = 0, {}
        stack = [(self.root, False)]
        while stack:
            nd, done = stack.pop()
            if not done:
                stack.append((nd, True))
                stack.extend((c, False) for c in nd.children.values())
                continue
            p = any([pinned.pop(id(c)) for c in nd.children.values()])
            if nd is not self.root:
                p = p or self.allocator.ref[nd.block] > 1
                count += 0 if p else 1
            pinned[id(nd)] = p
        return count

    def _iter_nodes(self):
        stack = list(self.root.children.values())
        while stack:
            nd = stack.pop()
            yield nd
            stack.extend(nd.children.values())

    def cached_blocks(self) -> list[int]:
        return [nd.block for nd in self._iter_nodes()]
