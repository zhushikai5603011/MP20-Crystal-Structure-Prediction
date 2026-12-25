"""Read the supplied MP-20 P1 CIFs and write split-local caches."""
import argparse, csv, pathlib, json, re
import numpy as np
from pymatgen.core import Element, Lattice

MAX = 20
KEYS = ["_cell_length_a", "_cell_length_b", "_cell_length_c",
        "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma"]

def number(x):
    return float(re.sub(r"\(\d+\)$", "", x.strip("'\"")))

def encode_lattice(mat):
    # Gram Cholesky yields a rotation-free positive-definite lattice encoding.
    L = np.linalg.cholesky(mat @ mat.T)
    return np.array([np.log(L[0,0]), np.log(L[1,1]), np.log(L[2,2]),
                     L[1,0]/L[0,0], L[2,0]/L[0,0], L[2,1]/L[1,1]], np.float32)

def decode_lattice(v,clip=True):
    a,b,c = np.exp(np.clip(v[:3], -1., 4.5) if clip else v[:3])
    u,w,q = np.clip(v[3:], -3., 3.) if clip else v[3:]
    return np.array([[a,0.,0.],[u*a,b,0.],[w*a,q*b,c]])

def canonical(z, f):
    # Group by multiplicity, then atomic number. Choose a translation anchor
    # among the first group by lexicographic comparison of sorted coordinates.
    uniq, counts = np.unique(z, return_counts=True)
    order = sorted(zip(counts.tolist(), uniq.tolist()))
    groups = [np.flatnonzero(z == e) for _, e in order]
    z_out = np.concatenate([z[g] for g in groups])
    best, best_key = None, None
    for anchor in groups[0]:
        fr = (f - f[anchor]) % 1.0
        fr[np.isclose(fr,1.,atol=1e-6)] = 0.
        out=[]
        for g in groups:
            x=fr[g]; rounded=np.round(x,5)
            out.append(x[np.lexsort((rounded[:,2],rounded[:,1],rounded[:,0]))])
        cand=np.concatenate(out)
        key=tuple(np.round(cand,5).ravel())
        if best_key is None or key<best_key: best,best_key=cand,key
    return z_out, best

def parse_cif(text):
    lines=text.splitlines()
    cells={}
    for line in lines:
        s=line.split()
        if len(s)>1 and s[0] in KEYS: cells[s[0]]=number(s[1])
    if len(cells)!=6: raise ValueError("missing lattice")
    # Use only the supplied P1 CIF; never the larger conventional cell.
    matrix=Lattice.from_parameters(*[cells[k] for k in KEYS]).matrix
    idx=next(i for i,x in enumerate(lines) if x.strip()=="_atom_site_occupancy")
    headers=[]
    j=idx
    while j>=0 and lines[j].strip().startswith("_atom_site_"):
        headers.insert(0, lines[j].strip()); j-=1
    keys=["_atom_site_type_symbol","_atom_site_fract_x","_atom_site_fract_y","_atom_site_fract_z","_atom_site_occupancy"]
    cols=[headers.index(k) for k in keys]
    z=[]; f=[]
    for line in lines[idx+1:]:
        s=line.strip()
        if not s or s.startswith(("_","loop_","data_","#")): break
        v=s.split()
        sym,x,y,w,occ=[v[i] for i in cols]
        if not np.isclose(number(occ),1.): raise ValueError("partial occupancy")
        z.append(Element(sym).Z); f.append([number(x),number(y),number(w)])
    z=np.array(z,np.int64); f=np.array(f,np.float64)
    if not 1<=len(z)<=MAX: raise ValueError(f"atom count {len(z)}")
    z,f=canonical(z,f)
    zp=np.zeros(MAX,np.int64); fp=np.zeros((MAX,3),np.float32)
    zp[:len(z)]=z; fp[:len(z)]=f
    return zp,fp,encode_lattice(matrix)

def run(source, out):
    source=pathlib.Path(source); out=pathlib.Path(out); out.mkdir(parents=True,exist_ok=True)
    csv.field_size_limit(10_000_000)
    report={}; ids_by={}
    for split in ("train","val","test"):
        zs=[]; fs=[]; ls=[]; ids=[]; bad=[]
        with (source/f"{split}.csv").open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                try:
                    z,x,l=parse_cif(row["cif"])
                    zs.append(z);fs.append(x);ls.append(l);ids.append(row["material_id"])
                except Exception as exc: bad.append([row["material_id"],str(exc)])
        if bad: raise RuntimeError(f"{split}: {len(bad)} parse failures, first: {bad[:5]}")
        ids_by[split]=set(ids)
        if len(ids_by[split])!=len(ids): raise ValueError(f"duplicate IDs: {split}")
        np.savez_compressed(out/f"{split}.npz",z=np.array(zs),frac=np.array(fs),
                            lattice=np.array(ls),ids=np.array(ids))
        report[split]={"count":len(ids),"max_atoms":int(np.max(np.count_nonzero(zs,axis=1))),
                       "parse_failures":len(bad)}
        print(split,report[split],flush=True)
    for a,b in [("train","val"),("train","test"),("val","test")]:
        if ids_by[a] & ids_by[b]: raise ValueError(f"split leakage {a}, {b}")
    (out/"dataset_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--out",default="data_cache")
    a=p.parse_args();run(a.data,a.out)
