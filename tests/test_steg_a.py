# tests/test_steg_a.py  (Phase 4, Part A test)
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from utils.steganography import (StegoError, bits_to_chunks, chunks_to_bits,
                                 center_fold, split_folded, build_cover_image,
                                 recover_original)

# Test 1: bits -> chunks -> bits (k = 3, with padding)
bits = [1, 0, 1, 0, 0, 1, 1, 1]            # 8 bits, not a multiple of 3
chunks = bits_to_chunks(bits, 3)
assert list(chunks) == [5, 1, 6]           # 101, 001, 110 (padded with one 0)
assert chunks_to_bits(chunks, 3)[:8] == bits
print("PASS: bits <-> chunks, chunks =", list(chunks))

# Test 2: center folding matches the paper's worked arrays (paper Fig. 3, k = 3)
d = np.array([0, 1, 4, 5, 6])
d1, d2 = split_folded(center_fold(d, 3))
print("d' =", list(center_fold(d, 3)), "| d1' =", list(d1), "| d2' =", list(d2))
assert list(d1) == [-2, -2, 0, 0, 1]       # d1' array in the paper's Fig. 3
assert list(d2) == [-2, -1, 0, 1, 1]       # d2' array in the paper's Fig. 3
print("PASS: d1' and d2' match the arrays shown in the paper's Fig. 3")

# Test 3: d1' + d2' = d' for every possible k=3 chunk, and ranges are small
every = np.arange(8)
a, b = split_folded(center_fold(every, 3))
assert list(a + b) == list(center_fold(every, 3))
assert a.min() >= -2 and a.max() <= 1 and b.min() >= -2 and b.max() <= 2
print("PASS: d1' + d2' = d' for all 8 chunk values (k=3)")

# Test 4: the 2x2 example from the paper's Fig. 6 (A, D, M, P = 10, 20, 30, 40)
small = np.array([[10, 20],
                  [30, 40]], dtype=np.uint8)
cover = build_cover_image(small)
expected = np.array([[10, 15, 15, 20],
                     [20, 25, 25, 30],
                     [20, 25, 25, 30],
                     [30, 35, 35, 40]], dtype=np.uint8)
print("cover for the 2x2 example:\n", cover)
assert cover.shape == (4, 4)
assert (cover == expected).all()
print("PASS: 2x2 cover image is correct")

# Test 5: size is (3N-2) x (3N-2), and recovery gives the original exactly
np.random.seed(7)
img = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
cover = build_cover_image(img)
assert cover.shape == (3 * 64 - 2, 3 * 64 - 2)
assert (recover_original(cover) == img).all()
print("PASS: 64x64 -> cover", cover.shape, "-> recovered image identical")

# Test 6: horizontal and vertical interpolated pixels come in equal pairs
assert (cover[0::3, 1::3] == cover[0::3, 2::3]).all()
assert (cover[1::3, 0::3] == cover[2::3, 0::3]).all()
print("PASS: interpolated pixel pairs are equal")

# Test 7: a size that cannot be a cover image is rejected
try:
    recover_original(np.zeros((100, 100), dtype=np.uint8))
except StegoError as e:
    print("PASS: bad size rejected ->", e)
else:
    raise AssertionError("FAIL: bad size was not detected")

print("\nAll Phase 4A tests passed.")