import unittest
import numpy as np
from forecast_baselines import lagged, evaluate

class Tests(unittest.TestCase):
    def test_alignment(self):
        a=np.arange(30).reshape(10,3)
        x,y,i=lagged(a)
        np.testing.assert_equal(x[0],np.r_[a[1],a[0]])
        np.testing.assert_equal(y,a[2:])
        np.testing.assert_equal(i,np.arange(2,10))
    def test_no_future_target_access(self):
        rng=np.random.default_rng(7)
        a=rng.normal(size=(50,3))
        i,y,p=evaluate(a,split=30,washout=3)
        b=a.copy();b[30:]+=1000
        ii,yy,q=evaluate(b,split=30,washout=3)
        for name in p:
            np.testing.assert_allclose(p[name][0],q[name][0])
        np.testing.assert_equal(i,ii)
