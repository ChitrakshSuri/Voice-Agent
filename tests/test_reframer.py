import pytest

from app.pipeline.reframer import Reframer

FRAME = bytes(range(256)) * 2 + bytes(128)  # 640 bytes = one 20 ms frame (320 samples)
CHUNK = 1024  # 512 samples


def test_320_sample_frames_become_512_sample_chunks():
    r = Reframer(CHUNK)
    counts = [len(r.push(FRAME)) for _ in range(8)]
    # 640*n bytes -> floor(640n/1024) chunks in total: 0,1,1,2,3,3,4,5
    assert [sum(counts[: i + 1]) for i in range(8)] == [0, 1, 1, 2, 3, 3, 4, 5]
    assert r.pending_bytes == 8 * 640 - 5 * CHUNK == 0


def test_chunks_are_exact_size_and_leftover_is_kept():
    r = Reframer(CHUNK)
    assert r.push(FRAME) == []
    assert r.pending_bytes == 640
    out = r.push(FRAME)
    assert [len(c) for c in out] == [CHUNK]
    assert r.pending_bytes == 1280 - CHUNK == 256


def test_no_bytes_lost_or_reordered():
    data = bytes(i % 251 for i in range(10_000))
    r = Reframer(CHUNK)
    out = b"".join(c for i in range(0, len(data), 333) for c in r.push(data[i : i + 333]))
    assert out + bytes(r._buf) == data


def test_one_big_push_gives_many_chunks():
    r = Reframer(CHUNK)
    assert len(r.push(bytes(CHUNK * 3 + 5))) == 3
    assert r.pending_bytes == 5


def test_odd_byte_counts_are_fine():
    r = Reframer(CHUNK)
    assert r.push(b"\x01") == []
    assert r.push(bytes(1022)) == []
    assert len(r.push(b"\x02")) == 1


def test_reset_and_validation():
    r = Reframer(CHUNK)
    r.push(FRAME)
    r.reset()
    assert r.pending_bytes == 0
    with pytest.raises(ValueError):
        Reframer(0)
