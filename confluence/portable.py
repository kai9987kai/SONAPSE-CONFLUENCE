"""Little-endian CFMODEL1 recurrent inference package, independent of training."""
import hashlib
import json
import math
import struct

import numpy as np

MAGIC = b"CFMODEL1"
ARCH = "tanh-rnn-v1"
NAMES = ("Wx", "Wh", "bh", "Wo", "bo")
MODES = ("zero", "int4", "row4", "group4", "int8", "fp16", "fp32")
MAX_BYTES = 16 * 1024 * 1024
MAX_VALUES = 4 * 1024 * 1024


def layout(shape, mode):
    n = math.prod(shape)
    group = {"row4": shape[-1], "group4": 32}.get(mode, n)
    scales = (n + group - 1) // group
    size = {"zero": 0, "int4": 4 + (n + 1)//2, "row4": 4*scales + (n+1)//2,
            "group4": 4*scales + (n+1)//2, "int8": 4+n, "fp16": 2*n, "fp32": 4*n}[mode]
    return group, scales, size


def encode_tensor(value, mode):
    a = np.asarray(value, dtype=np.float32)
    if not np.isfinite(a).all():
        raise ValueError("weights must be finite")
    if mode == "zero":
        return b""
    if mode in ("fp16", "fp32"):
        cast = a.astype("<f2" if mode == "fp16" else "<f4")
        if not np.isfinite(cast).all():
            raise ValueError("float cast overflow")
        return cast.tobytes()
    group, _, _ = layout(a.shape, mode)
    values = a.ravel()
    bound = 127 if mode == "int8" else 7
    scales = np.maximum.reduceat(np.abs(values), np.arange(0, values.size, group)) / bound
    scales[scales == 0] = 1
    q = np.rint(values / np.repeat(scales, group)[:values.size]).clip(-bound, bound).astype("i1")
    if mode == "int8":
        packed = q.tobytes()
    else:
        nibbles = q.view("u1") & 15
        packed_array = nibbles[::2].copy()
        packed_array[:len(q)//2] |= nibbles[1::2] << 4
        packed = packed_array.tobytes()
    return scales.astype("<f4").tobytes() + packed


def decode_tensor(raw, shape, mode):
    group, count, size = layout(shape, mode)
    if len(raw) != size:
        raise ValueError("tensor size mismatch")
    n = math.prod(shape)
    if mode == "zero":
        return np.zeros(shape, np.float32)
    if mode in ("fp16", "fp32"):
        result = np.frombuffer(raw, "<f2" if mode == "fp16" else "<f4").astype(np.float32)
    else:
        scales = np.frombuffer(raw[:4*count], "<f4")
        if not np.isfinite(scales).all() or not (scales > 0).all():
            raise ValueError("invalid scale")
        data = np.frombuffer(raw[4*count:], "u1")
        if mode == "int8":
            q = data.view("i1")
            if (q == -128).any():
                raise ValueError("noncanonical INT8")
        else:
            if n % 2 and data[-1] >> 4:
                raise ValueError("nonzero nibble padding")
            q = np.empty(n, "i1")
            q[::2] = data & 15
            q[1::2] = data[:n//2] >> 4
            q[q >= 8] -= 16
            if (q == -8).any():
                raise ValueError("noncanonical INT4")
        result = q * np.repeat(scales, group)[:n]
    if not np.isfinite(result).all():
        raise ValueError("nonfinite decoded tensor")
    return result.reshape(shape)


def validate_shapes(shapes):
    if set(shapes) != set(NAMES):
        raise ValueError("incorrect recurrent tensor set")
    for shape in shapes.values():
        if not isinstance(shape, (tuple, list)) or len(shape) not in (1, 2):
            raise ValueError("invalid tensor dimensions")
        if any(type(d) is not int or d < 1 for d in shape):
            raise ValueError("invalid dimension")
    if sum(map(math.prod, shapes.values())) > MAX_VALUES:
        raise ValueError("model exceeds decode limit")
    hidden, outputs = shapes["bh"][-1], shapes["bo"][-1]
    expected = [(shapes["Wx"][0], hidden), (hidden, hidden), (hidden,), (hidden, outputs), (outputs,)]
    if any(tuple(shapes[k]) != shape for k, shape in zip(NAMES, expected)):
        raise ValueError("inconsistent recurrent dimensions")


def json_bytes(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf8")


def dumps(weights, modes, metadata=None):
    shapes = {k: list(v.shape) for k, v in weights.items()}
    validate_shapes(shapes)
    if set(modes) != set(NAMES) or any(mode not in MODES for mode in modes.values()):
        raise ValueError("unknown tensor mode")
    descriptors = [[k, shapes[k], modes[k]] for k in NAMES]
    manifest = json_bytes({"arch": ARCH, "metadata": metadata or {}, "tensors": descriptors})
    if len(manifest) > 65536:
        raise ValueError("oversize manifest")
    body = MAGIC + struct.pack("<I", len(manifest)) + manifest
    body += b"".join(encode_tensor(weights[k], modes[k]) for k in NAMES)
    if len(body)+32 > MAX_BYTES:
        raise ValueError("oversize package")
    return body + hashlib.sha256(body).digest()


def sections(blob):
    if not 44 <= len(blob) <= MAX_BYTES or blob[:8] != MAGIC:
        raise ValueError("invalid CFMODEL1 header or size")
    view = memoryview(blob)
    if hashlib.sha256(view[:-32]).digest() != blob[-32:]:
        raise ValueError("integrity check failed")
    length, = struct.unpack_from("<I", blob, 8)
    pos = 12 + length
    if length > 65536 or pos > len(blob)-32:
        raise ValueError("manifest exceeds package bounds")
    manifest = json.loads(blob[12:pos])
    if not isinstance(manifest, dict) or manifest.get("arch") != ARCH:
        raise ValueError("unsupported architecture")
    descriptors = manifest.get("tensors")
    if not isinstance(descriptors, list) or len(descriptors) != len(NAMES):
        raise ValueError("invalid tensor manifest")
    shapes = {}
    for k, entry in zip(NAMES, descriptors):
        if not isinstance(entry, list) or len(entry) != 3 or entry[0] != k or entry[2] not in MODES:
            raise ValueError("invalid tensor descriptor")
        shapes[k] = entry[1]
    validate_shapes(shapes)
    weights = {}
    for k, shape, mode in descriptors:
        size = layout(shape, mode)[2]
        if pos+size > len(blob)-32:
            raise ValueError("tensor exceeds package bounds")
        weights[k] = (shape, mode, view[pos:pos+size])
        pos += size
    if pos != len(blob)-32 or not isinstance(manifest.get("metadata"), dict):
        raise ValueError("invalid package trailer or metadata")
    return weights, manifest["metadata"]


def loads(blob):
    tensors, metadata = sections(blob)
    return {k: decode_tensor(data, shape, mode) for k, (shape, mode, data) in tensors.items()}, metadata


def predict(weights, x, state=None):
    """Run a (time,input) sequence and return (time,output) logits and final state."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != weights["Wx"].shape[0]:
        raise ValueError("expected (time,input) sequence")
    h = np.zeros_like(weights["bh"]) if state is None else np.asarray(state, dtype=np.float32)
    if h.shape != weights["bh"].shape:
        raise ValueError("invalid state shape")
    logits = np.empty((len(x), len(weights["bo"])), np.float32)
    for t, observation in enumerate(x):
        h = np.tanh(observation @ weights["Wx"] + h @ weights["Wh"] + weights["bh"])
        logits[t] = h @ weights["Wo"] + weights["bo"]
    return logits, h

