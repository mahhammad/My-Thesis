"""Analytic fixtures, independent of the production datasets."""
import unittest
import numpy as np
from margin_lp import geometry,solve

def binary(points):
    return np.array([[1-v,v] for v in points],dtype=np.float64)

class MarginLPTests(unittest.TestCase):
    def run_case(self, a,b,c,expected):
        U=[binary([a]),binary([b]),binary([c])]
        p=[np.ones(1) for _ in U];y=np.array([0,0,1])
        _,C,Q,m,_=geometry(U,p,y)
        r=solve(U,p,y,Q,C,np.arange(3))
        self.assertAlmostEqual(r["alpha"],expected,places=7)
        self.assertAlmostEqual(r["alpha"],float(m.min()),places=7)
        self.assertLessEqual(r["gap_numerical"],1e-6)
    def test_negative(self):self.run_case(0,.6,.7,-.5)
    def test_zero(self):self.run_case(0,.5,.75,0)
    def test_positive(self):self.run_case(.125,.375,.75,.5)
    def test_one(self):self.run_case(.25,.25,.75,1)
    def test_flexible_and_fixed(self):
        U=[binary([.1,.4]),binary([.4,.1]),binary([.75,.75])]
        p=[np.array([.9,.1]) for _ in U];y=np.array([0,0,1])
        _,C,Q,m,_=geometry(U,p,y)
        r=solve(U,p,y,Q,C,np.arange(3))
        f=solve(U,p,y,Q,C,np.zeros(3,dtype=int))
        self.assertLess(m.min(),1)
        self.assertAlmostEqual(r["alpha"],1,places=7)
        self.assertAlmostEqual(f["alpha"],1,places=7)
    def test_degenerate_centers(self):
        with self.assertRaises(ValueError):
            geometry([binary([.5]),binary([.5])],[np.ones(1),np.ones(1)],np.array([0,1]))
if __name__=="__main__":unittest.main()
