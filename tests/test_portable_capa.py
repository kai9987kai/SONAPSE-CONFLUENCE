import hashlib
import itertools
import json
import struct
import unittest

import numpy as np

from confluence.capa import allocate
from confluence.portable import (MAGIC, MODES, NAMES, decode_tensor, dumps, encode_tensor,
                                json_bytes, loads, predict)


class PackageTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(441)
        self.weights = {k: rng.normal(size=shape).astype("f4") for k, shape in
                        zip(NAMES, [(3, 5), (5, 5), (5,), (5, 2), (2,)])}

    def test_signed_odd_int4(self):
        packed = encode_tensor(np.array([-7., 7., -1.]), "int4")
        self.assertEqual(packed[4:], bytes([0x79, 0x0f]))
        self.assertEqual(decode_tensor(packed, [3], "int4").tolist(), [-7., 7., -1.])
        with self.assertRaises(ValueError):
            decode_tensor(packed[:-1]+b"\xff", [3], "int4")

    def test_all_modes_stateful_inference(self):
        x = np.random.default_rng(40).normal(size=(13,3)).astype("f4")
        for mode in MODES:
            modes = dict.fromkeys(NAMES, mode)
            blob = dumps(self.weights, modes, {"labels": ["left","right"]})
            weights, meta = loads(blob)
            self.assertEqual(meta["labels"], ["left", "right"])
            self.assertEqual(blob, dumps(self.weights, modes, meta))
            logits, h = predict(weights, x)
            first, state = predict(weights, x[:5])
            last, final = predict(weights, x[5:], state)
            np.testing.assert_array_equal(np.vstack([first, last]), logits)
            np.testing.assert_array_equal(h, final)
            if mode == "fp32":
                np.testing.assert_array_equal(logits, predict(self.weights, x)[0])

    def test_bad_shapes_integrity_arch_and_trailer(self):
        blob = dumps(self.weights, dict.fromkeys(NAMES,"row4"))
        with self.assertRaises(ValueError):
            loads(blob[:-1])
        msize, = struct.unpack_from("<I", blob,8)
        meta = json.loads(blob[12:12+msize])
        for mutate in (lambda m: m.update(arch="unknown"),
                       lambda m: m["tensors"][0].__setitem__(1,[2**35,5]),
                       lambda m: m["tensors"][0].__setitem__(2,"int2")):
            copy = json.loads(json.dumps(meta))
            mutate(copy)
            manifest = json_bytes(copy)
            body = MAGIC + struct.pack("<I", len(manifest))+manifest+blob[12+msize:-32]
            with self.assertRaises(ValueError):
                loads(body+hashlib.sha256(body).digest())
        body = blob[:-32]+b"\0"
        with self.assertRaises(ValueError):
            loads(body+hashlib.sha256(body).digest())


class AllocationTests(unittest.TestCase):
    def test_exact_against_exhaustive(self):
        rng = np.random.default_rng(9)
        table = {k: [{"mode": mode,"bytes": i*3+2,"delta_loss": float(rng.random())}
                     for i, mode in enumerate(MODES[:4])] for k in NAMES}
        for budget in range(10, 42, 3):
            chosen = allocate(table,budget,"dp")
            expected = min(sum(o["delta_loss"] for o in opts)
                           for opts in itertools.product(*table.values())
                           if sum(o["bytes"] for o in opts)<=budget)
            selected = [next(o for o in table[k] if o["mode"]==chosen[k]) for k in NAMES]
            self.assertAlmostEqual(sum(o["delta_loss"] for o in selected),expected)
            for algo in ("dp","greedy"):
                path = allocate(table,budget,algo)
                self.assertLessEqual(sum(next(o["bytes"] for o in table[k] if o["mode"]==path[k])
                                         for k in NAMES),budget)
        with self.assertRaises(ValueError):
            allocate(table, 9, "dp")

