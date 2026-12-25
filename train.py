"""Train only on train.npz, select checkpoint by validation denoising loss."""
import argparse, pathlib, json, csv, random, time
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from model import Denoiser,schedule,denoise_loss

def prepare(data,mu,sigma,limit,seed):
    idx=np.arange(len(data["z"]))
    if limit and limit<len(idx): idx=np.random.default_rng(seed).choice(idx,limit,replace=False)
    z=torch.from_numpy(data["z"][idx]).long()
    frac=torch.from_numpy(data["frac"][idx]).float()
    frac=(2*frac-1)*(z>0).unsqueeze(-1)
    lat=torch.from_numpy((data["lattice"][idx]-mu)/sigma).float()
    return TensorDataset(z,frac,lat)

def run(a):
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    if a.device=="auto": a.device="cuda" if torch.cuda.is_available() else "cpu"
    device=torch.device(a.device)
    path=pathlib.Path(a.cache); out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    tr=np.load(path/"train.npz");va=np.load(path/"val.npz")
    # When testing a reduced training set, statistics come only from that subset.
    tr_idx=np.arange(len(tr["z"]))
    if a.train_limit and a.train_limit<len(tr_idx):
        tr_idx=np.random.default_rng(a.seed).choice(tr_idx,a.train_limit,replace=False)
    mu=tr["lattice"][tr_idx].mean(0);sigma=tr["lattice"][tr_idx].std(0).clip(0.02)
    train=prepare(tr,mu,sigma,a.train_limit,a.seed)
    val=prepare(va,mu,sigma,a.val_limit,a.seed+1)
    dl=DataLoader(train,batch_size=a.batch,shuffle=True,num_workers=0,
                  generator=torch.Generator().manual_seed(a.seed))
    vl=DataLoader(val,batch_size=a.batch,shuffle=False,num_workers=0)
    net=Denoiser(a.hidden,a.steps).to(device);alpha=schedule(a.steps,device)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=1e-4)
    best=float("inf");history=[]
    cfg=vars(a).copy();cfg.update({"train_count":len(train),"val_count":len(val),"parameters":sum(p.numel() for p in net.parameters())})
    (out/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    print("config",cfg,flush=True)
    for epoch in range(1,a.epochs+1):
        ts=time.time();net.train();tl=0.;n=0
        for z,c,l in dl:
            z,c,l=z.to(device),c.to(device),l.to(device)
            loss,_,_=denoise_loss(net,z,c,l,alpha)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
            tl+=float(loss.detach())*len(z);n+=len(z)
        net.eval();vloss=0.;vc=0.;vlatt=0.;nv=0
        g=torch.Generator(device=device).manual_seed(a.seed+100)
        with torch.no_grad():
            for z,c,l in vl:
                z,c,l=z.to(device),c.to(device),l.to(device)
                loss,cl,ll=denoise_loss(net,z,c,l,alpha,g)
                vloss+=float(loss)*len(z);vc+=float(cl)*len(z);vlatt+=float(ll)*len(z);nv+=len(z)
        row={"epoch":epoch,"train_loss":tl/n,"val_loss":vloss/nv,"val_coord":vc/nv,"val_lattice":vlatt/nv,"seconds":round(time.time()-ts,2)}
        history.append(row)
        with (out/"history.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=row.keys());w.writeheader();w.writerows(history)
        if row["val_loss"]<best:
            best=row["val_loss"]
            torch.save({"model":net.state_dict(),"hidden":a.hidden,"steps":a.steps,
                        "mu":torch.tensor(mu),"sigma":torch.tensor(sigma),"epoch":epoch},out/"best.pt")
        print(row,flush=True)
    print("Best val loss",best,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",default="data_cache");p.add_argument("--out",default="runs/main")
    p.add_argument("--epochs",type=int,default=30);p.add_argument("--batch",type=int,default=256)
    p.add_argument("--hidden",type=int,default=96);p.add_argument("--steps",type=int,default=64)
    p.add_argument("--device",default="auto");p.add_argument("--threads",type=int,default=4)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--lr",type=float,default=0.001)
    p.add_argument("--train-limit",type=int,default=0);p.add_argument("--val-limit",type=int,default=2048)
    run(p.parse_args())
