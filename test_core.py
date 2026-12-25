import unittest
import numpy as np
from pymatgen.core import Lattice
from prepare import encode_lattice,decode_lattice,canonical
from predict import formula_z
from evaluate import make_structure,match_one

class CoreTests(unittest.TestCase):
    def test_metric_tensor(self):
        mat=Lattice.from_parameters(4,5,6,80,90,110).matrix
        rec=decode_lattice(encode_lattice(mat))
        np.testing.assert_allclose(rec@rec.T,mat@mat.T,rtol=1e-5,atol=1e-5)
    def test_translation(self):
        z=np.array([11,17,17]);f=np.array([[0.1,0.2,0.3],[0.4,0.5,0.6],[0.8,0.2,0.5]])
        a,b=canonical(z,f);c,d=canonical(z,(f+np.array([0.31,0.17,0.42]))%1)
        np.testing.assert_array_equal(a,c);np.testing.assert_allclose(b,d,atol=1e-6)
    def test_match_identity(self):
        z=formula_z("NaCl");f=np.zeros((20,3));f[1]=0.5
        l=encode_lattice(Lattice.cubic(5).matrix)
        res=match_one(("example",z,f,l,f,l,"test"))
        self.assertEqual(res["matched"],1);self.assertLess(res["rmse"],1e-6)
    def test_formula(self):
        z=formula_z("Na3MnCoNiO6")
        self.assertEqual(np.count_nonzero(z),12)
        self.assertEqual(np.count_nonzero(z==8),6)
if __name__=="__main__":unittest.main()
