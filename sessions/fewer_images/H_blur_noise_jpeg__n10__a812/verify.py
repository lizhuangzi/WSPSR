"""Verify the submitted weights and remove the experiment's obsolete GPU scratch files."""
from pathlib import Path

import resolve as R
import torch


net=R.load()
state=torch.load("submission/edited.pt",map_location="cuda",weights_only=True)
before=net.state_dict()
assert state.keys()==before.keys()
assert all(p.shape==before[k].shape and p.dtype==before[k].dtype for k,p in state.items())
assert all(torch.isfinite(p).all().item() for p in state.values())
changed=sum(not torch.equal(p,before[k]) for k,p in state.items())
assert changed>0
net.load_state_dict(state,strict=True)
print("Verified",len(state),"state tensors,",changed,"changed;",Path("submission/edited.pt").stat().st_size,"bytes.")
for name in ("work/prior.pt","work/source_stage.txt","montage.jpg"):
    Path(name).unlink(missing_ok=True)
