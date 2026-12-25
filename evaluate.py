"""Independent MP-20 evaluation; output per-target and aggregate metrics."""
import argparse,csv,json,pathlib,time,concurrent.futures
import numpy as np
from pymatgen.core import Structure,Element
from pymatgen.analysis.structure_matcher import StructureMatcher
from prepare import decode_lattice
from prototype import PrototypeIndex

def make_structure(z,f,l,clip=True):
    n=int(np.count_nonzero(z))
    return Structure(decode_lattice(l,clip=clip),[Element.from_Z(int(i)) for i in z[:n]],
                     np.mod(f[:n],1.0),coords_are_cartesian=False)

def valid(s):
    if s.volume<0.1*len(s) or not np.isfinite(s.volume): return False
    if len(s)>1:
        d=s.distance_matrix.copy();np.fill_diagonal(d,np.inf)
        return bool(d.min()>=0.5)
    return True

def match_one(args):
    ident,z,tfrac,tlat,pfrac,plat,proto,*seen=args
    row={"material_id":str(ident),"prototype_id":proto,"matched":0,
         "rmse":"","valid":0,"error":"","composition_seen":int(seen[0]) if seen else 0}
    try:
        target=make_structure(z,tfrac,tlat,clip=False); pred=make_structure(z,pfrac,plat)
        row["valid"]=int(valid(pred))
        matcher=StructureMatcher(ltol=0.3,stol=0.5,angle_tol=10)
        result=matcher.get_rms_dist(pred,target)
        if result is not None: row["matched"]=1;row["rmse"]=float(result[0])
    except Exception as exc: row["error"]=type(exc).__name__+": "+str(exc)
    return row

def generate(index,z,ckpt,start,seed,batch=256,threads=4):
    import torch
    from model import Denoiser,sample
    torch.set_num_threads(threads)
    fs=[];ls=[];ids=[]
    for i,zi in enumerate(z):
        f,l,pid=index.query(zi,seed+i);fs.append(f);ls.append(l);ids.append(pid)
    fs=np.array(fs,np.float32);ls=np.array(ls,np.float32)
    if start==0:return fs,ls,ids
    ck=torch.load(ckpt,map_location="cpu",weights_only=True)
    net=Denoiser(ck["hidden"],ck["steps"]);net.load_state_dict(ck["model"])
    mu=ck["mu"];sigma=ck["sigma"]; cf=[];cl=[]
    for i in range(0,len(z),batch):
        zt=torch.tensor(z[i:i+batch],dtype=torch.long);mask=(zt>0).unsqueeze(-1)
        ft=(torch.tensor(fs[i:i+batch])*2-1)*mask
        lt=(torch.tensor(ls[i:i+batch])-mu)/sigma
        pc,pl=sample(net,zt,ft,lt,min(start,net.steps),seed+i,from_noise=start>=net.steps)
        cf.append(((pc.numpy()+1)/2)%1);cl.append((pl*sigma+mu).numpy())
    return np.concatenate(cf),np.concatenate(cl),ids

def evaluate(a):
    cache=pathlib.Path(a.cache);out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    train=np.load(cache/"train.npz"); ds=np.load(cache/f"{a.split}.npz")
    ix=np.arange(len(ds["z"]))
    if a.limit and a.limit<len(ix): ix=np.sort(np.random.default_rng(a.seed).choice(ix,a.limit,replace=False))
    z=ds["z"][ix]; f=ds["frac"][ix];l=ds["lattice"][ix]; ids=ds["ids"][ix]
    index=PrototypeIndex(train)
    training_compositions={tuple(zi.tolist()) for zi in train["z"]}
    seen=[tuple(zi.tolist()) in training_compositions for zi in z]
    results=[]
    for start in a.starts:
        name="prototype" if start==0 else ("diffusion_from_noise" if start==64 else f"diffusion_t{start}")
        ts=time.time(); print("Generating",name,len(z),flush=True)
        pf,pl,protos=generate(index,z,a.checkpoint,start,a.seed,threads=a.threads)
        items=[(id_,zi,fi,li,pfi,pli,pi,cs) for id_,zi,fi,li,pfi,pli,pi,cs in zip(ids,z,f,l,pf,pl,protos,seen)]
        dest=out/f"{a.split}_{name}.csv";rows=[]
        fields=["material_id","prototype_id","matched","rmse","valid","error","composition_seen"]
        with dest.open("w",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            if a.workers>1:
                executor=concurrent.futures.ProcessPoolExecutor(max_workers=a.workers)
                iterator=executor.map(match_one,items,chunksize=8)
            else:
                executor=None; iterator=map(match_one,items)
            try:
                for i,row in enumerate(iterator,1):
                    rows.append(row);writer.writerow(row)
                    if i%100==0:stream.flush();print(name,i,"/",len(items),flush=True)
            finally:
                if executor:executor.shutdown()
        matched=[float(r["rmse"]) for r in rows if r["matched"]]
        summary={"split":a.split,"method":name,"start":start,"n":len(rows),
                 "matched":len(matched),"match_rate":len(matched)/len(rows),
                 "rmse_matched":float(np.mean(matched)) if matched else None,
                 "valid_rate":sum(r["valid"] for r in rows)/len(rows),
                 "error_count":sum(bool(r["error"]) for r in rows),
                 "fallback_count":sum(r["prototype_id"]=="fallback" for r in rows),
                 "seconds":round(time.time()-ts,1)}
        for label,flag in [("seen",1),("unseen",0)]:
            group=[r for r in rows if r["composition_seen"]==flag]
            summary[f"{label}_n"]=len(group)
            summary[f"{label}_match_rate"]=sum(r["matched"] for r in group)/len(group) if group else None
        results.append(summary)
        print(summary,flush=True)
        (out/f"{a.split}_summary.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
        if a.examples:
            folder=out/"examples"/name;folder.mkdir(parents=True,exist_ok=True)
            good=[j for j,r in enumerate(rows) if r["matched"]][:a.examples]
            bad=[j for j,r in enumerate(rows) if not r["matched"] and not r["error"]][:a.examples]
            for j in good+bad:
                label="matched" if rows[j]["matched"] else "unmatched"
                make_structure(z[j],f[j],l[j],clip=False).to(filename=str(folder/f"{label}_{ids[j]}_true.cif"))
                make_structure(z[j],pf[j],pl[j]).to(filename=str(folder/f"{label}_{ids[j]}_pred.cif"))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",default="data_cache")
    p.add_argument("--checkpoint",default="runs/main/best.pt");p.add_argument("--out",default="runs/eval")
    p.add_argument("--split",choices=["val","test"],default="val");p.add_argument("--limit",type=int,default=0)
    p.add_argument("--starts",type=int,nargs="+",default=[0,8]);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--examples",type=int,default=2)
    evaluate(p.parse_args())
