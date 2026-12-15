import random

from loopserve.blocks import BlockAllocator
from loopserve.radix import RadixCache

BS = 4


def _owned(alloc, n):
    return [alloc.allocate() for _ in range(n)]


def test_match_returns_the_longest_whole_block_prefix():
    alloc = BlockAllocator(16)
    rc = RadixCache(alloc, BS)
    toks = list(range(10))  # 2 full blocks + 2 tokens
    blocks = _owned(alloc, 3)
    assert rc.insert(toks, blocks) == 2  # the partial block is not cached
    assert rc.match(toks) == blocks[:2]
    assert rc.match(toks[:7]) == blocks[:1]
    assert rc.match([0, 1, 2, 9]) == []
    assert rc.match(list(range(8)) + [99, 98, 97, 96]) == blocks[:2]


def test_tree_holds_one_reference_per_cached_block():
    alloc = BlockAllocator(8)
    rc = RadixCache(alloc, BS)
    blocks = _owned(alloc, 2)
    rc.insert(list(range(8)), blocks)
    assert [alloc.ref[b] for b in blocks] == [2, 2]
    for b in blocks:  # the sequence finishes
        alloc.decref(b)
    assert [alloc.ref[b] for b in blocks] == [1, 1] and alloc.num_free == 6
    alloc.check()


def test_duplicate_insert_keeps_the_first_copy():
    alloc = BlockAllocator(8)
    rc = RadixCache(alloc, BS)
    first, second = _owned(alloc, 1), _owned(alloc, 1)
    rc.insert([1, 2, 3, 4], first)
    assert rc.insert([1, 2, 3, 4], second) == 0
    assert rc.match([1, 2, 3, 4]) == first
    assert alloc.ref[second[0]] == 1  # still only the caller's


def test_eviction_is_lru_and_leaves_first():
    alloc = BlockAllocator(8)
    rc = RadixCache(alloc, BS)
    a, b = _owned(alloc, 2), _owned(alloc, 2)
    rc.insert([1] * 4 + [2] * 4, a)  # path a: two blocks
    rc.insert([3] * 4 + [4] * 4, b)  # path b: two blocks
    for blk in a + b:
        alloc.decref(blk)
    ta, tb = [1] * 4 + [2] * 4, [3] * 4 + [4] * 4
    rc.match(ta)  # touch a: b is now least recently used
    assert rc.evict(1) == 1
    assert rc.match(tb) == b[:1]  # b's leaf went first; its parent is still cached
    assert rc.match(ta) == a
    assert rc.evict(10) == 3 and rc.num_nodes == 0 and alloc.num_free == 8
    alloc.check()


def test_blocks_in_use_are_never_evicted():
    alloc = BlockAllocator(8)
    rc = RadixCache(alloc, BS)
    blocks = _owned(alloc, 3)
    rc.insert(list(range(12)), blocks)  # still referenced by the "sequence"
    assert rc.num_evictable_blocks() == 0
    assert rc.evict(8) == 0
    alloc.decref(blocks[2])  # the sequence lets go of its last block only
    assert rc.num_evictable_blocks() == 1
    assert rc.evict(8) == 1
    assert rc.match(list(range(12))) == blocks[:2]


def test_inner_node_with_a_pinned_child_is_kept():
    alloc = BlockAllocator(8)
    rc = RadixCache(alloc, BS)
    blocks = _owned(alloc, 2)
    rc.insert(list(range(8)), blocks)
    alloc.decref(blocks[0])  # parent unreferenced, child still in use
    assert rc.num_evictable_blocks() == 0
    assert rc.evict(8) == 0


def test_random_insert_evict_keeps_refcounts_consistent():
    rng = random.Random(0)
    alloc = BlockAllocator(64)
    rc = RadixCache(alloc, BS)
    vocab = [0, 1]  # tiny alphabet: lots of shared prefixes
    for _ in range(300):
        n = rng.randint(1, 6)
        toks = [rng.choice(vocab) for _ in range(n * BS)]
        hit = rc.match(toks)
        for blk in hit:
            alloc.incref(blk)
        need = n - len(hit)
        if alloc.num_free < need:
            rc.evict(need - alloc.num_free)
        if alloc.num_free < need:
            for blk in hit:
                alloc.decref(blk)
            continue
        table = hit + [alloc.allocate() for _ in range(need)]
        rc.insert(toks, table)
        for blk in table:
            alloc.decref(blk)
        alloc.check()
        cached = rc.cached_blocks()
        assert len(cached) == len(set(cached)) == rc.num_nodes
        assert all(alloc.ref[b] == 1 for b in cached)  # only the tree holds them now
        assert alloc.num_used == len(cached)
