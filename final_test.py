"""Choose nonzero refinement level on validation, then run held-out test."""
import pathlib,json,subprocess,sys
if __name__=="__main__":
    v=json.loads(pathlib.Path("runs/validation/val_summary.json").read_text(encoding="utf-8"))
    candidates=[r for r in v if 0<r["start"]<64]
    best=max(candidates,key=lambda r:(r["match_rate"],-(r["rmse_matched"] if r["rmse_matched"] is not None else 1e6)))
    print("Frozen validation-selected refinement step:",best["start"],flush=True)
    out=pathlib.Path("runs/test");out.mkdir(parents=True,exist_ok=True)
    (out/"selection.json").write_text(json.dumps({"chosen_start":best["start"],"selection_rule":"Highest validation match rate and lower matched RMSE as tiebreaker","validation":best},indent=2),encoding="utf-8")
    subprocess.run([sys.executable,"-B","evaluate.py","--split","test","--starts","0",str(best["start"]),"64","--workers","4","--out",str(out),"--examples","2"],check=True)
