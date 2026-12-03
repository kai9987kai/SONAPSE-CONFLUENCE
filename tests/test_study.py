import unittest
import numpy as np
from confluence.study import (causal_filter, dataset, domain_metadata, forward,
                             language_rows, metrics, SPLITS, VOCAB)


class SequenceTests(unittest.TestCase):
    def test_semantic_split(self):
        seen=set()
        for split in SPLITS:
            rows=language_rows(split)
            keys={tuple(sorted(((r[3],r[5]),(r[9],r[11])))) for r in rows}
            self.assertFalse(seen & keys)
            seen.update(keys)
            self.assertEqual(len(set(map(tuple,rows))),len(rows))

    def test_filter_causal_and_phase_limited(self):
        x,_=dataset("environment","test",.2)
        result=causal_filter(x)
        np.testing.assert_array_equal(result[:,:,2:],x[:,:,2:])
        for i in range(x.shape[1]):
            np.testing.assert_array_equal(causal_filter(x[:,:i+1]),result[:,:i+1])

    def test_matched_noise_and_split(self):
        for split in SPLITS:
            x,y=dataset("environment",split)
            noisy,yn=dataset("environment",split,.2)
            np.testing.assert_array_equal(y,yn)
            np.testing.assert_array_equal(x[:,:,2:],noisy[:,:,2:])
            self.assertTrue(np.all(y[:,:-1]==-100))
            self.assertTrue(np.all(y[:,-1]==x[:,0,:2].argmax(1)))

    def test_reference_recurrence_and_metric(self):
        w={k:np.ones(shape,dtype='f') for k,shape in
           {"Wx":(1,2),"Wh":(2,2),"bh":(2,),"Wo":(2,2),"bo":(2,)}.items()}
        z,h=forward(w,np.zeros((3,4,1),dtype='f'))
        self.assertEqual(z.shape,(3,4,2))
        self.assertTrue((h[:,1]>h[:,0]).all())
        self.assertAlmostEqual(metrics(z,np.zeros((3,4),int))["loss"],np.log(2))
        self.assertEqual(domain_metadata("language")["vocabulary"],VOCAB)


if __name__=="__main__":
    unittest.main()
