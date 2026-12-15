import pytest

from loopserve.blocks import BlockAllocator, OutOfBlocks, blocks_needed


def test_allocate_until_empty_then_raise():
    a = BlockAllocator(3)
    got = [a.allocate() for _ in range(3)]
    assert sorted(got) == [0, 1, 2] and a.num_free == 0
    with pytest.raises(OutOfBlocks):
        a.allocate()
    a.check()


def test_shared_block_is_freed_by_the_last_reference():
    a = BlockAllocator(2)
    b = a.allocate()
    a.incref(b)
    assert a.decref(b) is False and a.num_free == 1
    assert a.decref(b) is True and a.num_free == 2
    a.check()


def test_refcount_misuse_is_an_error():
    a = BlockAllocator(2)
    with pytest.raises(ValueError):
        a.decref(0)
    with pytest.raises(ValueError):
        a.incref(1)
    with pytest.raises(ValueError):
        BlockAllocator(0)


def test_freed_blocks_are_reused():
    a = BlockAllocator(2)
    x, y = a.allocate(), a.allocate()
    a.decref(x)
    assert a.allocate() == x
    a.check()
    assert y != x


@pytest.mark.parametrize("n,bs,want", [(0, 16, 0), (1, 16, 1), (16, 16, 1), (17, 16, 2), (100, 4, 25)])
def test_blocks_needed(n, bs, want):
    assert blocks_needed(n, bs) == want
