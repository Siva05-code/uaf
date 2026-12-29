"""Validate both Kaggle states and export aggregate histories only."""
import csv
from pathlib import Path
import torch
import uaf

def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)

def main():
    import sys
    partial = '--interim' in sys.argv
    ref = load("outputs/v2/uaf_v2_resume.pt")
    out = Path("results/ablation")
    out.mkdir(parents=True, exist_ok=True)
    for variant in ["full", "uncertainty", "frequency"]:
        state = ref if variant == "full" else load(Path(".private", variant+"-results", "uaf_v2_resume.pt"))
        assert state["manifest"] == ref["manifest"]
        assert state["config"] == (ref["config"] if variant=="full" else dict(ref["config"], variant=variant))
        history = state["history"]
        assert state["updates"] == len(history)*624 + len(state["losses"])
        assert all(r["epoch"]==i+1 and r["n"]==624 and r["lr"]==ref["history"][i]["lr"] for i,r in enumerate(history))
        uaf.variant = variant
        model = uaf.UAF()
        model.load_state_dict(state["weights"])
        assert all(torch.isfinite(x).all() for x in model.parameters())
        print(variant, len(history), state["updates"], sum(p.numel() for p in model.parameters()))
        if variant!="full":
            if partial and variant=="frequency":
                assert 1<=len(history)<=16
            else:
                assert len(history)==16 and state["updates"]==9984
            with (out/(variant+".csv")).open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(history[0]),lineterminator="\n")
                writer.writeheader()
                writer.writerows(history)
if __name__=="__main__":
    main()
