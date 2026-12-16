# tests/test_steg_b.py  (Phase 4, Part B test)
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from utils.steganography import (StegoError, build_cover_image, recover_original,
                                 embed_data, extract_data, capacity_bits, _pair_info)

np.random.seed(3)
img = np.random.randint(0, 256, (64, 64), dtype=np.uint8)   # uses the full 0..255 range
cover = build_cover_image(img)
cap = capacity_bits(cover, 3)
print("Cover:", cover.shape, "| capacity:", cap, "bits =", cap // 8, "bytes")

# Test 1: round trip with random bits
bits = np.random.randint(0, 2, 2000).tolist()
stego = embed_data(cover, bits, 3)
out = extract_data(stego, 3)
assert out[:len(bits)] == bits
print("PASS: 2000 random bits embedded and extracted exactly")

# Test 2: original image is recovered perfectly
assert (recover_original(stego) == img).all()
print("PASS: original image recovered pixel for pixel")

# Test 3: original pixels untouched, and every pixel changed by at most 2
assert (stego[::3, ::3] == cover[::3, ::3]).all()
change = np.abs(stego.astype(int) - cover.astype(int))
assert change.max() <= 2
print("PASS: original pixels untouched; max change per pixel =", int(change.max()))

# Test 4: Sval1 - Sval2 = d' for each used pair (paper Eq. 4 and 5)
r1, c1, r2, c2, p, eligible = _pair_info(stego, 3)
first = np.flatnonzero(eligible)[0]
d_prime = int(stego[r1[first], c1[first]]) - int(stego[r2[first], c2[first]])
assert -4 <= d_prime <= 3
print("PASS: first pair difference d' =", d_prime)

# Test 5: every chunk value 0..7 survives, including d'=0 (chunk 100) and d'=-4 (chunk 000)
all_chunks = []
for v in [0, 1, 2, 3, 4, 5, 6, 7] * 5:
    all_chunks += [(v >> 2) & 1, (v >> 1) & 1, v & 1]
s2 = embed_data(cover, all_chunks, 3)
assert extract_data(s2, 3)[:len(all_chunks)] == all_chunks
print("PASS: all 8 chunk values round trip (sign and zero problems fixed)")

# Test 6: image with extreme pixels (0 and 255), eligibility is recomputed correctly
extreme = np.random.choice([0, 1, 2, 128, 253, 254, 255], (40, 40)).astype(np.uint8)
ecover = build_cover_image(extreme)
ecap = capacity_bits(ecover, 3)
ebits = np.random.randint(0, 2, ecap // 2).tolist()
estego = embed_data(ecover, ebits, 3)
assert extract_data(estego, 3)[:len(ebits)] == ebits
assert (recover_original(estego) == extreme).all()
print("PASS: extreme-value image: round trip OK, capacity", ecap, "bits")

# Test 7: a pure black image has no usable space (all P = 0), so embedding is refused
black = build_cover_image(np.zeros((20, 20), dtype=np.uint8))
assert capacity_bits(black, 3) == 0
try:
    embed_data(black, [1, 0, 1], 3)
except StegoError as e:
    print("PASS: black image refused ->", e)
else:
    raise AssertionError("FAIL: black image should have no capacity")

# Test 8: too much data is refused
try:
    embed_data(cover, [1] * (cap + 3), 3)
except StegoError as e:
    print("PASS: oversized data refused ->", e)
else:
    raise AssertionError("FAIL: oversized data was not refused")

# Test 9: modifying an interpolated pixel is detected
tampered = stego.copy()
tampered[r1[first], c1[first]] = np.uint8(min(255, int(tampered[r1[first], c1[first]]) + 30))
try:
    extract_data(tampered, 3)
except StegoError as e:
    print("PASS: tampered pixel detected ->", e)
else:
    raise AssertionError("FAIL: tampered pixel was not detected")

# Test 10: a cropped image is rejected
try:
    extract_data(stego[:-5, :-5], 3)
except StegoError as e:
    print("PASS: cropped image rejected ->", e)
else:
    raise AssertionError("FAIL: cropped image was not detected")

print("\nAll Phase 4B tests passed.")