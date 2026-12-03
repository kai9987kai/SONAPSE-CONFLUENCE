import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from confluence.perception import LocalBelief,translate
from confluence.portable import loads,predict
from confluence.study import dataset


class ReleaseTests(unittest.TestCase):
    def test_shifts_drop_unseen_edge(self):
        a=np.arange(25).reshape(1,5,5)
        shifted=translate(a,0,1)
        np.testing.assert_array_equal(shifted[:,:,:4],a[:,:,1:])
        self.assertFalse(shifted[:,:,-1].any())

    def test_filter_has_no_cross_episode_state(self):
        rng=np.random.default_rng(19)
        frames=rng.integers(0,2,(12,2,55)).astype("f")
        frames[:,:,50:54]=0
        frames[1:,:,51]=1
        batched=LocalBelief(2)
        singles=[LocalBelief(1),LocalBelief(1)]
        for obs in frames:
            result=batched.step(obs)
            np.testing.assert_array_equal(result,np.concatenate([a.step(x[None]) for a,x in zip(singles,obs)]))
            self.assertTrue(np.all(result[:,[12,37]]==0))

    def test_deployed_outputs_replay_receipts(self):
        trials=json.loads(Path("reports/compression.json").read_text())["trials"]
        for t in trials:
            r=next(v for v in t["methods"] if v["method"]==t["selected_by_calibration"])
            blob=Path("exports",t["export"]).read_bytes()
            self.assertEqual(hashlib.sha256(blob).hexdigest(),r["sha256"])
            self.assertEqual(len(blob),r["package_bytes"])
            w,meta=loads(blob)
            self.assertEqual(meta["domain"],t["domain"])
            x,y=dataset(t["domain"],"test")
            labels=np.stack([predict(w,seq)[0].argmax(1) for seq in x])
            self.assertAlmostEqual(np.mean(labels[y>=0]==y[y>=0]),r["test"]["0.0"]["accuracy"])

    def test_grounded_partitions(self):
        from confluence.grounded import make_data,SPLITS
        seen=set()
        for split in SPLITS:
            x,_=make_data(split,0)
            keys=set(map(tuple,x[:,2:4].tolist()))
            self.assertFalse(keys & seen)
            seen.update(keys)
