# tests/test_token.py  (Phase 2 test)
import os
import sys

# Let this test file find the 'utils' folder (one level up)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from utils.token import (TokenError, build_token, parse_token, compute_image_hash,
                         bytes_to_bits, bits_to_bytes, parse_token_from_bits)

np.random.seed(1)
image = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
img_hash = compute_image_hash(image)

token = build_token("P-1001", "Rahul Sharma", "Pneumonia", "Dr. Meera Rao", img_hash)
print("Token size:", len(token), "bytes =", len(token) * 8, "bits")


def expect_error(func, label):
    try:
        func()
    except TokenError as e:
        print("PASS:", label, "->", e)
    else:
        raise AssertionError("FAIL: " + label + " was not detected")


# Test 1: round trip
info = parse_token(token)
assert info["patient_name"] == "Rahul Sharma" and info["image_hash"] == img_hash
print("PASS: round trip (bytes)")

# Test 2: bytes -> bits -> bytes
assert bits_to_bytes(bytes_to_bits(token)) == token
print("PASS: bytes <-> bits")

# Test 3: token read from bits with extra padding at the end
bits = bytes_to_bits(token) + [0, 1, 0, 1, 1]
assert parse_token_from_bits(bits)["patient_id"] == "P-1001"
print("PASS: padding after the token is ignored")

# Test 4: one character edited inside the token must be detected
edited = bytearray(token)
pos = token.find(b"Rahul")
edited[pos] ^= 1          # 'R' becomes 'S'
expect_error(lambda: parse_token(bytes(edited)), "one-character edit")

# Test 5: one flipped bit anywhere in the bit stream
bad_bits = bytes_to_bits(token)
bad_bits[200] ^= 1
expect_error(lambda: parse_token_from_bits(bad_bits), "single flipped bit")

# Test 6: truncated data
expect_error(lambda: parse_token_from_bits(bytes_to_bits(token)[:300]), "truncated token")

# Test 7: random bits are not a token
expect_error(lambda: parse_token_from_bits([1, 0] * 400), "random data")

# Test 8: empty field rejected
expect_error(lambda: build_token("P-1", "", "Flu", "Dr. A", img_hash), "empty name")

# Test 9: image hash changes when ONE pixel changes
image2 = image.copy()
image2[10, 10] = (int(image2[10, 10]) + 1) % 256
assert compute_image_hash(image2) != img_hash
print("PASS: hash detects a 1-pixel change")

# Test 10: non-English characters
t2 = build_token("P-2", "Anjali Kumārī", "Fracture", "Dr. Ravi", img_hash)
assert parse_token(t2)["patient_name"] == "Anjali Kumārī"
print("PASS: unicode characters")

print("\nAll Phase 2 tests passed.")