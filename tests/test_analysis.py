"""Small deterministic tests for analysis; no benchmark data required."""
import pathlib
import sys
import unittest

sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"scripts"))
from paired_stats import paired, top

class Analysis(unittest.TestCase):
    def test_exact_gain(self):
        c={"truth":[[3.,2.,1.]]*12,"methods":{"a":[[3.,2.,1.]]*12,"b":[[1.,2.,3.]]*12},"nc":3}
        v=paired(c,"a","b",1,100,1)
        self.assertEqual(v["delta"],1)
        self.assertEqual(v["ci95"],[1,1])
        self.assertEqual(v["boundary_tie_queries"],0)
    def test_tie(self):
        self.assertEqual(top([1.,1.,0.],1),({0},True))
    def test_zero(self):
        c={"truth":[[3.,2.,1.]]*12,"methods":{"a":[[3.,2.,1.]]*12,"b":[[3.,2.,1.]]*12},"nc":3}
        self.assertEqual(paired(c,"a","b",2,100)["ci95"],[0,0])

if __name__=="__main__":
    unittest.main()
