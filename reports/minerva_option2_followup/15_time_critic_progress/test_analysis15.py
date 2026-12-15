import unittest
import numpy as np
from analyze15 import classify,pair,avgboot,weights,gains,meta

class TestAnalysis(unittest.TestCase):
    def test_ties_and_thresholds(self):
        x=np.array([[3.,2.,2.,1.]])
        y=np.array([[True,False,True,False]])
        auc,ap=classify(x,y,np.ones_like(y))
        self.assertAlmostEqual(float(auc[0]),.875)
        self.assertAlmostEqual(float(ap[0]),(1+2/3)/2)
        a,p=classify(x*0,y,np.ones_like(y))
        self.assertEqual(a[0],.5)
        self.assertEqual(p[0],.5)

    def test_bootstrap_repeats_full_scenes(self):
        x=np.array([[1.,2.,3.],[2.,4.,1.],[6.,4.,3.]])
        y=x>2
        mask=np.ones_like(y);mask[2,2]=False
        w=np.array([[1,1,1],[2,1,0],[0,1,2]])
        a,b=classify(x,y,mask,w)
        for m,row in enumerate(w):
            j=np.repeat(np.arange(len(row)),row)
            p,q=classify(x[j],y[j],mask[j])
            self.assertAlmostEqual(p[0],a[m])
            self.assertAlmostEqual(q[0],b[m])

    def test_pair_margin_and_unknown(self):
        x=np.array([[0.,1.,1.],[0.,3.,4.]])
        y=np.array([[0.,1.,2.],[0.,np.nan,0.]])
        a,n=pair(x,y)
        self.assertEqual(n.tolist(),[3,0])
        self.assertAlmostEqual(a[0],2.5/3)
        self.assertTrue(np.isnan(a[1]))
        self.assertEqual(pair(x,y,2)[1].tolist(),[1,0])
        self.assertAlmostEqual(gains(x[:1],y[:1])[0],.5)

    def test_sampling(self):
        ix=[i for i,m in enumerate(meta) if int(m['k'])>=10]
        w=weights(ix,100)
        self.assertEqual(len(ix),240)
        for task in '052':
            for backend in ('WSL','EGL5090'):
                for g in ('ordinary','event'):
                    pick=[j for j,i in enumerate(ix) if meta[i]['task']==task and meta[i]['backend']==backend and meta[i]['group']==g]
                    self.assertTrue((w[:,pick].sum(1)==len(pick)).all())

if __name__=='__main__':unittest.main()
