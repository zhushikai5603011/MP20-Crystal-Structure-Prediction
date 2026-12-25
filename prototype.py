"""Training-only stoichiometric prototype retrieval."""
import collections
import warnings
import numpy as np
from scipy.spatial import cKDTree
from pymatgen.core import Element

FEATURES=np.zeros((119,4))
for i in range(1,119):
    e=Element.from_Z(i)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='No Pauling electronegativity.*')
            x=float(e.X)
        x=x if np.isfinite(x) else 1.5
    except (TypeError,ValueError): x=1.5
    FEATURES[i]=[e.Z/118, (e.row or 0)/7, (e.group or 0)/18, x/4]

def describe(z):
    z=z[z>0]
    elem,counts=np.unique(z,return_counts=True)
    idx=np.lexsort((elem,counts));elem=elem[idx];counts=counts[idx]
    return tuple(counts.tolist()),FEATURES[elem].ravel()

class PrototypeIndex:
    def __init__(self,train):
        self.z=train["z"];self.frac=train["frac"];self.lat=train["lattice"]
        self.ids=train["ids"]; groups=collections.defaultdict(list)
        for i,z in enumerate(self.z):
            k,v=describe(z);groups[k].append((i,v))
        self.trees={k:(np.array([i for i,_ in rows]),cKDTree(np.array([v for _,v in rows])))
                    for k,rows in groups.items()}
        self.fallback=self.lat.mean(0)
    def query(self,z,seed=42):
        key,feat=describe(z)
        if key not in self.trees:
            rng=np.random.default_rng(seed);c=np.zeros((20,3),np.float32)
            c[z>0]=rng.random((int((z>0).sum()),3))
            return c,self.fallback.copy(),"fallback"
        ids,tree=self.trees[key];_,j=tree.query(feat,k=1)
        idx=ids[j]
        return self.frac[idx].copy(),self.lat[idx].copy(),str(self.ids[idx])
