# utils/token.py  (Phase 2: token generation and extraction)
import hashlib
import json
import struct
import zlib

import numpy as np

MAGIC = b"MP"                 # marks a MedProtect token
HEADER_SIZE = 6               # 2 bytes magic + 4 bytes length
CRC_SIZE = 4
MAX_PAYLOAD_BYTES = 4096      # safety limit against corrupted length values

# (label shown in messages, maximum characters allowed)
FIELD_RULES = {
    "patient_id":   ("Patient ID", 50),
    "patient_name": ("Patient Name", 100),
    "diagnosis":    ("Diagnosis", 200),
    "doctor":       ("Doctor Details", 100),
}


class TokenError(Exception):
    """Raised when a token cannot be built or is not valid."""


# ---------------------------------------------------------------
# 1. Image fingerprint
# ---------------------------------------------------------------
def compute_image_hash(image):
    """Return the SHA-256 fingerprint (64 hex characters) of a grayscale image."""
    arr = np.ascontiguousarray(image)
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise TokenError("Image must be a 2-D grayscale uint8 array.")
    h = hashlib.sha256()
    h.update(f"{arr.shape[0]}x{arr.shape[1]}".encode("ascii"))  # include the size
    h.update(arr.tobytes())                                      # include every pixel
    return h.hexdigest()


# ---------------------------------------------------------------
# 2. Build a token
# ---------------------------------------------------------------
def build_token(patient_id, patient_name, diagnosis, doctor, image_hash):
    """Return the token as bytes."""
    values = {
        "patient_id": patient_id,
        "patient_name": patient_name,
        "diagnosis": diagnosis,
        "doctor": doctor,
    }

    clean = {}
    for key, (label, limit) in FIELD_RULES.items():
        text = str(values[key]).strip()
        if not text:
            raise TokenError(f"{label} cannot be empty.")
        if len(text) > limit:
            raise TokenError(f"{label} is too long (maximum {limit} characters).")
        clean[key] = text

    if len(image_hash) != 64:
        raise TokenError("Image hash must be 64 hex characters.")

    payload_dict = {
        "pid": clean["patient_id"],
        "name": clean["patient_name"],
        "dx": clean["diagnosis"],
        "doc": clean["doctor"],
        "hash": image_hash,
    }
    payload = json.dumps(payload_dict, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")

    header = MAGIC + struct.pack(">I", len(payload))
    crc = zlib.crc32(header + payload) & 0xFFFFFFFF
    return header + payload + struct.pack(">I", crc)


# ---------------------------------------------------------------
# 3. Read a token back
# ---------------------------------------------------------------
def parse_token(data):
    """Check a token's bytes and return its details as a dictionary."""
    if len(data) < HEADER_SIZE + CRC_SIZE:
        raise TokenError("Token is too short.")
    if data[:2] != MAGIC:
        raise TokenError("No MedProtect token found.")

    length = struct.unpack(">I", data[2:6])[0]
    if length > MAX_PAYLOAD_BYTES:
        raise TokenError("Token length is invalid.")

    total = HEADER_SIZE + length + CRC_SIZE
    if len(data) < total:
        raise TokenError("Token is incomplete.")

    body = data[:HEADER_SIZE + length]
    stored_crc = struct.unpack(">I", data[HEADER_SIZE + length:total])[0]
    if zlib.crc32(body) & 0xFFFFFFFF != stored_crc:
        raise TokenError("Token checksum failed: the embedded data is corrupted or altered.")

    try:
        payload = json.loads(data[HEADER_SIZE:HEADER_SIZE + length].decode("utf-8"))
        result = {
            "patient_id": payload["pid"],
            "patient_name": payload["name"],
            "diagnosis": payload["dx"],
            "doctor": payload["doc"],
            "image_hash": payload["hash"],
        }
    except (ValueError, KeyError, TypeError):
        raise TokenError("Token content is not valid.")

    if len(result["image_hash"]) != 64:
        raise TokenError("Token content is not valid.")
    return result


# ---------------------------------------------------------------
# 4. Bytes <-> bits (used by the embedding code in Phase 4)
# ---------------------------------------------------------------
def bytes_to_bits(data):
    """b'A' -> [0,1,0,0,0,0,0,1]"""
    bits = []
    for byte in data:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    return bits


def bits_to_bytes(bits):
    """Reverse of bytes_to_bits. Extra bits at the end (less than 8) are ignored."""
    usable = (len(bits) // 8) * 8
    out = bytearray()
    for start in range(0, usable, 8):
        value = 0
        for b in bits[start:start + 8]:
            value = (value << 1) | b
        out.append(value)
    return bytes(out)


def parse_token_from_bits(bits):
    """
    Read a token from the START of a bit list. Extra bits after the token
    (padding) are ignored because the header tells us the token's length.
    """
    if len(bits) < HEADER_SIZE * 8:
        raise TokenError("Not enough data to contain a token.")

    header = bits_to_bytes(bits[:HEADER_SIZE * 8])
    if header[:2] != MAGIC:
        raise TokenError("No MedProtect token found.")

    length = struct.unpack(">I", header[2:6])[0]
    if length > MAX_PAYLOAD_BYTES:
        raise TokenError("Token length is invalid.")

    needed_bits = (HEADER_SIZE + length + CRC_SIZE) * 8
    if len(bits) < needed_bits:
        raise TokenError("Token is incomplete.")

    return parse_token(bits_to_bytes(bits[:needed_bits]))