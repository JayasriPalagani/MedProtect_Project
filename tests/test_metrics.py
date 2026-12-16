# tests/test_metrics.py  (Phase 3 test)
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from utils.metrics import (MetricsError, calculate_mse, calculate_psnr,
                           calculate_ssim, calculate_all)

np.random.seed(1)
img = np.random.randint(0, 256, (64, 64), dtype=np.uint8)

# Test 1: identical images
assert calculate_mse(img, img) == 0
assert calculate_psnr(img, img) == float("inf")
assert abs(calculate_ssim(img, img) - 1.0) < 1e-9
print("PASS: identical images -> MSE 0, PSNR infinity, SSIM 1.0")

# Test 2: exactly one pixel changed by 10 -> MSE = 100 / (64*64)
changed = img.copy()
changed[5, 5] = (int(changed[5, 5]) + 10) % 256
if abs(int(changed[5, 5]) - int(img[5, 5])) != 10:      # wrapped around, so change direction
    changed[5, 5] = (int(img[5, 5]) - 10) % 256
expected_mse = 100 / (64 * 64)
assert abs(calculate_mse(img, changed) - expected_mse) < 1e-9
print("PASS: one pixel changed by 10 -> MSE =", round(calculate_mse(img, changed), 6))

# Test 3: PSNR matches the formula 10*log10(255^2 / MSE) by hand
expected_psnr = 10 * np.log10(255 ** 2 / expected_mse)
assert abs(calculate_psnr(img, changed) - expected_psnr) < 1e-6
print("PASS: PSNR matches the formula ->", round(calculate_psnr(img, changed), 3), "dB")

# Test 4: SSIM is below 1 when images differ, and still valid
s = calculate_ssim(img, changed)
assert 0 < s < 1.0
print("PASS: SSIM for a changed image ->", round(s, 6))

# Test 5: more damage gives a worse score
noisy = np.clip(img.astype(int) + np.random.randint(-20, 21, img.shape), 0, 255).astype(np.uint8)
assert calculate_psnr(img, noisy) < calculate_psnr(img, changed)
assert calculate_ssim(img, noisy) < calculate_ssim(img, changed)
print("PASS: heavier noise gives lower PSNR and lower SSIM")

# Test 6: uint8 wrap-around is handled (5 vs 10 must give difference 5, not 251)
a = np.full((8, 8), 5, dtype=np.uint8)
b = np.full((8, 8), 10, dtype=np.uint8)
assert calculate_mse(a, b) == 25
print("PASS: uint8 subtraction does not wrap around")

# Test 7: different sizes are rejected
try:
    calculate_mse(img, img[:32, :32])
except MetricsError as e:
    print("PASS: size mismatch rejected ->", e)
else:
    raise AssertionError("FAIL: size mismatch was not detected")

# Test 8: calculate_all returns a tidy dictionary
print("calculate_all:", calculate_all(img, changed))
print("calculate_all (identical):", calculate_all(img, img))

print("\nAll Phase 3 tests passed.")