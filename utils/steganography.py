# utils/steganography.py  (Phase 4, Part A)
# Center folding + interpolation (cover image) + original recovery.
import numpy as np

K_DEFAULT = 3          # chunk size in bits (the paper uses k = 3)


class StegoError(Exception):
    """Raised when embedding or extraction cannot be done."""


def _check_k(k):
    if not (2 <= k <= 6):
        raise StegoError("k must be between 2 and 6.")


# ---------------------------------------------------------------
# 1. Bits -> k-bit chunks -> decimal values d   (paper Step 1)
# ---------------------------------------------------------------
def bits_to_chunks(bits, k=K_DEFAULT):
    """[1,0,1, 0,0,1] with k=3 -> [5, 1]. Zeros are added at the end if needed."""
    _check_k(k)
    bits = list(bits)
    while len(bits) % k != 0:
        bits.append(0)                       # padding (the token header hides it later)
    arr = np.array(bits, dtype=np.int64).reshape(-1, k)
    weights = 2 ** np.arange(k - 1, -1, -1)  # for k=3: [4, 2, 1]
    return arr @ weights


def chunks_to_bits(chunks, k=K_DEFAULT):
    """Reverse of bits_to_chunks: [5, 1] with k=3 -> [1,0,1, 0,0,1]."""
    _check_k(k)
    bits = []
    for d in chunks:
        d = int(d)
        for i in range(k - 1, -1, -1):
            bits.append((d >> i) & 1)
    return bits


# ---------------------------------------------------------------
# 2. Center folding  (paper Eq. 1, 2, 3)
# ---------------------------------------------------------------
def center_fold(d, k=K_DEFAULT):
    """d' = d - 2^(k-1).  For k=3, d in 0..7 becomes d' in -4..3."""
    _check_k(k)
    return np.asarray(d, dtype=np.int64) - 2 ** (k - 1)


def split_folded(d_prime):
    """d1' = floor(d'/2),  d2' = ceil(d'/2).  Always d1' + d2' = d'."""
    d_prime = np.asarray(d_prime, dtype=np.int64)
    d1 = np.floor_divide(d_prime, 2)         # floor, also correct for negatives
    d2 = d_prime - d1                        # equals ceil(d'/2)
    return d1, d2


# ---------------------------------------------------------------
# 3. Cover image (3N-2 x 3N-2)  (paper Steps 4 to 7)
# ---------------------------------------------------------------
def cover_size(height, width):
    return 3 * height - 2, 3 * width - 2


def build_cover_image(img):
    """
    Original pixel (i, j) goes to (3i, 3j).
    Between two horizontal neighbours: 2 new pixels, both = average of the two.
    Between two vertical neighbours:   2 new pixels, both = average of the two.
    The 4 pixels inside each 3x3 cell: average of the cell's 4 corner pixels.
    """
    if img.ndim != 2 or img.dtype != np.uint8:
        raise StegoError("Image must be a 2-D grayscale uint8 array.")
    h, w = img.shape
    if h < 2 or w < 2:
        raise StegoError("Image is too small.")

    src = img.astype(np.int32)
    cover = np.zeros(cover_size(h, w), dtype=np.int32)

    cover[::3, ::3] = src                                  # original pixels

    hp = (src[:, :-1] + src[:, 1:]) // 2                   # horizontal averages
    cover[::3, 1::3] = hp
    cover[::3, 2::3] = hp

    vp = (src[:-1, :] + src[1:, :]) // 2                   # vertical averages
    cover[1::3, ::3] = vp
    cover[2::3, ::3] = vp

    cell = (src[:-1, :-1] + src[:-1, 1:] + src[1:, :-1] + src[1:, 1:]) // 4
    for r in (1, 2):                                       # filler pixels
        for c in (1, 2):
            cover[r::3, c::3] = cell

    return cover.astype(np.uint8)


# ---------------------------------------------------------------
# 4. Recover the original image  (paper Algorithm 2, last part)
# ---------------------------------------------------------------
def original_size_from_cover(cover_h, cover_w):
    """Inverse of cover_size. Raises an error if the size cannot be a cover image."""
    if (cover_h + 2) % 3 != 0 or (cover_w + 2) % 3 != 0:
        raise StegoError("Image size is not valid for a MedProtect image "
                         "(it may have been cropped or resized).")
    return (cover_h + 2) // 3, (cover_w + 2) // 3


def recover_original(stego):
    """Keep only the pixels at (3i, 3j). They were never changed."""
    if stego.ndim != 2:
        raise StegoError("Image must be a 2-D grayscale array.")
    original_size_from_cover(*stego.shape)                 # validates the size
    return stego[::3, ::3].copy()


# ===============================================================
# Part B: embedding and extraction
# ===============================================================
def _pair_info(cover, k=K_DEFAULT):
    """
    Locate every interpolated pixel pair, in the paper's order:
    all horizontal pairs first, then all vertical pairs.
    Returns r1, c1, r2, c2 (positions), P (reference value) and an 'eligible' mask.
    P is computed ONLY from original pixels (positions that are multiples of 3),
    which embedding never changes, so the extractor gets the same P.
    """
    _check_k(k)
    src = cover.astype(np.int32)
    ch, cw = src.shape

    # horizontal pairs: columns 3j+1 and 3j+2 on rows 0, 3, 6, ...
    rows = np.arange(0, ch, 3)
    cols = np.arange(1, cw - 1, 3)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    hr1, hc1 = rr.ravel(), cc.ravel()
    hp = (src[hr1, hc1 - 1] + src[hr1, hc1 + 2]) // 2

    # vertical pairs: rows 3i+1 and 3i+2 on columns 0, 3, 6, ... (column by column)
    cols = np.arange(0, cw, 3)
    rows = np.arange(1, ch - 1, 3)
    cc, rr = np.meshgrid(cols, rows, indexing="ij")
    vr1, vc1 = rr.ravel(), cc.ravel()
    vp = (src[vr1 - 1, vc1] + src[vr1 + 2, vc1]) // 2

    r1 = np.concatenate([hr1, vr1])
    c1 = np.concatenate([hc1, vc1])
    r2 = np.concatenate([hr1, vr1 + 1])
    c2 = np.concatenate([hc1 + 1, vc1])
    p = np.concatenate([hp, vp])

    half = 2 ** (k - 1)
    eligible = (p >= half) & (p <= 256 - half)
    return r1, c1, r2, c2, p, eligible


def capacity_bits(cover, k=K_DEFAULT):
    """How many bits this cover image can hold."""
    eligible = _pair_info(cover, k)[5]
    return int(eligible.sum()) * k


def embed_data(cover, bits, k=K_DEFAULT):
    """Embed a list of 0/1 bits into the cover image. Returns the stego image."""
    if cover.ndim != 2 or cover.dtype != np.uint8:
        raise StegoError("Cover image must be a 2-D grayscale uint8 array.")

    chunks = bits_to_chunks(bits, k)
    r1, c1, r2, c2, p, eligible = _pair_info(cover, k)

    available = int(eligible.sum())
    if len(chunks) > available:
        raise StegoError(
            f"Image is too small: needs {len(chunks) * k} bits of space "
            f"but only {available * k} bits are available."
        )

    # use the first len(chunks) eligible pairs
    idx = np.flatnonzero(eligible)[:len(chunks)]
    d1, d2 = split_folded(center_fold(chunks, k))

    stego = cover.astype(np.int32)
    stego[r1[idx], c1[idx]] = p[idx] + d1       # Sval1 = Pval1 + d1'
    stego[r2[idx], c2[idx]] = p[idx] - d2       # Sval2 = Pval2 - d2'

    if stego.min() < 0 or stego.max() > 255:    # should never happen
        raise StegoError("Pixel overflow detected during embedding.")
    return stego.astype(np.uint8)
def extract_data(stego, k=K_DEFAULT):
    """
    Read the bits back from every eligible pair (signed difference).
    Returns a list of bits. It may include padding bits after the real data,
    and the token header tells us where the real data ends.
    """
    if stego.ndim != 2:
        raise StegoError("Image must be a 2-D grayscale array.")
    original_size_from_cover(*stego.shape)       # size must be 3N-2

    r1, c1, r2, c2, p, eligible = _pair_info(stego, k)
    idx = np.flatnonzero(eligible)

    s = stego.astype(np.int32)
    d_prime = s[r1[idx], c1[idx]] - s[r2[idx], c2[idx]]    # signed difference
    d = d_prime + 2 ** (k - 1)

    if len(d) and (d.min() < 0 or d.max() > 2 ** k - 1):
        raise StegoError("Embedded data is damaged: the image has been modified.")

    shifts = np.arange(k - 1, -1, -1)
    return ((d[:, None] >> shifts) & 1).ravel().tolist()


# ===============================================================
# Part C: protect and verify (joins token.py and the RDH core)
# ===============================================================
from utils.token import (TokenError, build_token, parse_token_from_bits,
                         compute_image_hash, bytes_to_bits)


def protect_image(gray, patient_id, patient_name, diagnosis, doctor, k=K_DEFAULT):
    """
    gray: 2-D uint8 square image.
    Returns a dictionary with the cover image, stego image and token size.
    """
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise StegoError("Image must be a 2-D grayscale uint8 array.")
    if gray.shape[0] != gray.shape[1]:
        raise StegoError("Image must be square (width = height).")
    if gray.shape[0] < 16:
        raise StegoError("Image is too small (minimum 16 x 16 pixels).")

    image_hash = compute_image_hash(gray)
    token = build_token(patient_id, patient_name, diagnosis, doctor, image_hash)
    cover = build_cover_image(gray)
    stego = embed_data(cover, bytes_to_bits(token), k)    # may raise StegoError
    return {
        "cover": cover,
        "stego": stego,
        "token_bytes": len(token),
        "capacity_bits": capacity_bits(cover, k),
    }


def verify_image(stego, k=K_DEFAULT):
    """
    Returns a dictionary:
      authentic (True/False), reason (text), failed_step (None or 1..5),
      details (patient info or None), recovered (original image or None)
    """
    def fail(step, reason):
        return {"authentic": False, "reason": reason, "failed_step": step,
                "details": None, "recovered": None}

    # Step 1: size check
    if stego.ndim != 2 or stego.dtype != np.uint8:
        return fail(1, "Image is not an 8-bit grayscale image.")
    if stego.shape[0] != stego.shape[1]:
        return fail(1, "Image is not square: it may have been cropped or resized.")
    try:
        original_size_from_cover(*stego.shape)
    except StegoError as e:
        return fail(1, str(e))

    # Step 2: extract bits and read the token
    try:
        bits = extract_data(stego, k)
    except StegoError as e:
        return fail(2, str(e))
    try:
        info = parse_token_from_bits(bits)
    except TokenError as e:
        return fail(2, str(e))

    # Step 3: recover the original image
    recovered = recover_original(stego)

    # Step 4: hash check
    if compute_image_hash(recovered) != info["image_hash"]:
        return fail(4, "Image hash does not match: the image pixels have been modified.")

    # Step 5: re-embed check (catches edits to filler pixels)
    try:
        token = build_token(info["patient_id"], info["patient_name"],
                            info["diagnosis"], info["doctor"], info["image_hash"])
        rebuilt = embed_data(build_cover_image(recovered), bytes_to_bits(token), k)
    except (StegoError, TokenError):
        return fail(5, "Image could not be rebuilt from its embedded data.")
    if not np.array_equal(rebuilt, stego):
        return fail(5, "Image differs from the original protected image: "
                       "some pixels have been modified.")

    return {"authentic": True, "reason": "Image is authentic and unmodified.",
            "failed_step": None, "details": info, "recovered": recovered}