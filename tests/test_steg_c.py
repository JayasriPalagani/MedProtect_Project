# tests/test_steg_c.py  (Phase 4C test)
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from utils.steganography import protect_image, verify_image, StegoError
from utils.metrics import calculate_all

np.random.seed(5)
# smooth-ish test image with a dark border, a bit like a real scan
base = np.random.randint(40, 200, (96, 96)).astype(np.uint8)
img = base.copy()
img[:10, :] = 0

result = protect_image(img, "P-1001", "Rahul Sharma", "Pneumonia", "Dr. Meera Rao")
stego, cover = result["stego"], result["cover"]
print("Token:", result["token_bytes"], "bytes | capacity:", result["capacity_bits"], "bits")
print("Stego shape:", stego.shape)

# Test 1: clean image is authentic, details and original recovered exactly
v = verify_image(stego)
assert v["authentic"], v["reason"]
assert v["details"]["patient_name"] == "Rahul Sharma"
assert v["details"]["doctor"] == "Dr. Meera Rao"
assert np.array_equal(v["recovered"], img)
print("PASS: clean image authentic; details read; original recovered exactly")

# Test 2: metrics (cover vs stego) and recovered vs original
print("Metrics cover vs stego   :", calculate_all(cover, stego))
print("Metrics original vs recov:", calculate_all(img, v["recovered"]))
assert calculate_all(img, v["recovered"])["mse"] == 0

# Test 3: edit an ORIGINAL pixel -> must fail
t = stego.copy()
t[30, 30] = (int(t[30, 30]) + 5) % 256          # (30,30) is a multiple of 3
v = verify_image(t)
assert not v["authentic"]
print("PASS: original pixel edit detected at step", v["failed_step"], "->", v["reason"])

# Test 4: edit a FILLER pixel (position 1,1 inside a cell) -> must fail
t = stego.copy()
t[31, 31] = (int(t[31, 31]) + 9) % 256
v = verify_image(t)
assert not v["authentic"]
print("PASS: filler pixel edit detected at step", v["failed_step"], "->", v["reason"])

# Test 5: edit an interpolated (data) pixel slightly -> must fail
t = stego.copy()
t[0, 1] = (int(t[0, 1]) + 1) % 256
v = verify_image(t)
assert not v["authentic"]
print("PASS: data pixel edit detected at step", v["failed_step"], "->", v["reason"])

# Test 6: cropped and resized images
v = verify_image(stego[:-4, :-4])
assert not v["authentic"] and v["failed_step"] == 1
print("PASS: cropped image rejected ->", v["reason"])

# Test 7: an ordinary image (never protected) is not accepted
plain = np.random.randint(0, 256, (190, 190)).astype(np.uint8)
v = verify_image(plain)
assert not v["authentic"]
print("PASS: unprotected image rejected at step", v["failed_step"], "->", v["reason"])

# Test 8: simulated JPEG-like damage (small random noise everywhere)
noisy = np.clip(stego.astype(int) + np.random.randint(-2, 3, stego.shape), 0, 255).astype(np.uint8)
v = verify_image(noisy)
assert not v["authentic"]
print("PASS: noisy image rejected ->", v["reason"])

# Test 9: tiny and non-square images refused at protection time
for bad in (np.zeros((8, 8), dtype=np.uint8), np.zeros((40, 50), dtype=np.uint8)):
    try:
        protect_image(bad, "P", "N", "D", "Dr")
    except StegoError as e:
        print("PASS: protect refused ->", e)
    else:
        raise AssertionError("FAIL: bad image was accepted")

# Test 10: every single pixel of a small image, flip it, and confirm detection
small = np.random.randint(30, 220, (16, 16)).astype(np.uint8)
s_small = protect_image(small, "P-2", "Anita", "Fracture", "Dr. Rao")["stego"]
assert verify_image(s_small)["authentic"]
missed = 0
for r in range(s_small.shape[0]):
    for c in range(s_small.shape[1]):
        t = s_small.copy()
        t[r, c] = (int(t[r, c]) + 1) % 256
        if verify_image(t)["authentic"]:
            missed += 1
print("Single-pixel edits missed (out of", s_small.size, "):", missed)
assert missed == 0
print("PASS: every possible single-pixel edit was detected")

print("\nAll Phase 4C tests passed.")