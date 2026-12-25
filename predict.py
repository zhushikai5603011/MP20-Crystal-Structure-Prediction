"""Predict a crystal from an explicit integral cell composition."""
import argparse,pathlib
import numpy as np
from pymatgen.core import Composition
from prepare import MAX
from prototype import PrototypeIndex
from evaluate import generate,make_structure

def formula_z(formula):
    comp=Composition(formula);z=np.zeros(MAX,dtype=np.int64);i=0
    for e,n in sorted(comp.items(),key=lambda en:(en[1],en[0].Z)):
        if n!=int(n) or n<=0 or i+int(n)>MAX:raise ValueError("Supply 1–20 integral atoms per cell.")
        z[i:i+int(n)]=e.Z;i+=int(n)
    if i==0:raise ValueError("Empty formula")
    return z

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--formula",required=True);p.add_argument("--out",default="predicted.cif")
    p.add_argument("--cache",default="data_cache");p.add_argument("--checkpoint",default="runs/main/best.pt")
    p.add_argument("--start",type=int,default=8);p.add_argument("--seed",type=int,default=42)
    a=p.parse_args();z=formula_z(a.formula)[None]
    train=np.load(pathlib.Path(a.cache)/"train.npz")
    f,l,ids=generate(PrototypeIndex(train),z,a.checkpoint,a.start,a.seed)
    s=make_structure(z[0],f[0],l[0]);s.to(filename=a.out)
    print("Saved",a.out,"composition",s.composition.formula,"prototype",ids[0])
