import unittest
from pathlib import Path
import tempfile
import numpy as np
from diagnose16 import components, opposite, run, H, OFFSETS, a, read_panel, SOURCE

class GridTest(unittest.TestCase):
    def test_known_sources(self):
        s=np.array([-3.,-1.,1.,3.])[None,None,:,None]
        c=np.array([-1.,0.,1.])[None,None,None,:]
        u,v,i=components(s+c)
        np.testing.assert_allclose([u.item(),v.item(),i.item()],[5,2/3,0])
        u,v,i=components(s*c)
        np.testing.assert_allclose([u.item(),v.item(),i.item()],[0,0,10/3])

    def test_crossed_flips(self):
        z=np.broadcast_to(np.array([-1,-1,1,1])[None,None,:,None],(2,6,4,3))
        np.testing.assert_allclose(opposite(z,2)[0],2/3)
        np.testing.assert_allclose(opposite(z,3)[0],0)

    def test_identical_repeats(self):
        ids=[int(m['index']) for m in read_panel(a.R/'metadata.csv')]
        with np.load(SOURCE) as f:
            ii=[list(f['id']).index(i) for i in ids]
            jj=[list(f['H']).index(k) for k in H]
            base=f['pred_success_5'][:,ii,:,:][:,:,:,jj].transpose(1,2,0,3)
            end=f['end'][ii]
        with tempfile.TemporaryDirectory() as path:
            p=Path(path)
            np.savez(p/'identical.npz',ids=ids,H=H,offsets=[800,*OFFSETS],
                     scores=np.repeat(base[:,:,None],5,2),end=np.repeat(end[:,:,None],5,2))
            run(p/'identical.npz',p,10)
            for row in a.read(p/'stability.csv'):
                self.assertEqual(float(row['suffix_flip']),0.)
                self.assertEqual(int(row['both_signs']),0)
            self.assertEqual(len(a.read(p/'votes.csv')),144)

if __name__=='__main__':unittest.main()
