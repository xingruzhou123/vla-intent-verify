"""S0a downloads (owner go-ahead 2026-11-11). Checkpoints -> HF cache; frame datasets -> data/s0a/."""
import shutil, json, sys
from huggingface_hub import snapshot_download
def free(): return shutil.disk_usage("/home").free/1e9
log={"free_gb_before":free(),"items":[]}
FLOOR=40.0
items=[("dataset","pepijn223/robocasa_CoffeeSetupMug"),("dataset","pepijn223/robocasa_PickPlaceCounterToCabinet"),
       ("dataset","lerobot/droid_100"),("dataset","lerobot/libero"),
       ("model","lerobot/pi05_robocasa"),("model","lerobot/pi05_droid")]
for kind,repo in items:
    if free()<FLOOR+1: print("STOP: free space",free()); break
    kw=dict(repo_id=repo,repo_type=kind)
    if kind=="dataset": kw["local_dir"]="data/s0a/"+repo.replace("/","__")
    p=snapshot_download(**kw)
    from huggingface_hub import HfApi
    sha=HfApi().repo_info(repo,repo_type=kind).sha
    log["items"].append({"repo":repo,"kind":kind,"path":p,"revision":sha,"free_gb_after":free()})
    print(repo,sha,round(free(),2),flush=True)
log["free_gb_after"]=free()
json.dump(log,open("data/s0a/download_log.json","w"),indent=1)
print("DONE",log["free_gb_before"],log["free_gb_after"])
