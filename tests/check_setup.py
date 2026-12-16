# tests/check_setup.py
import sys
from importlib.metadata import version

import cv2
import numpy
import PIL
import skimage
from skimage.metrics import structural_similarity

print("Python       :", sys.version.split()[0])
print("Flask        :", version("flask"))
print("OpenCV       :", cv2.__version__)
print("NumPy        :", numpy.__version__)
print("Pillow       :", PIL.__version__)
print("scikit-image :", skimage.__version__)

img = numpy.random.randint(0, 256, (64, 64), dtype=numpy.uint8)
print("SSIM test    :", structural_similarity(img, img))

print("\nSetup OK: all libraries are working.")