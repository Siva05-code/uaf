"""Build the inference state without a V5 checkpoint or optimizer state."""
from pathlib import Path
import torch
from uaf_net import UAFNet, CHECKPOINT


def export():
    root = CHECKPOINT.parents[1]
    model = UAFNet()
    for module, filename in [(model.backbone, "v2/best.pt"),
                             (model.refiner, "v4/control_epoch12.pt"),
                             (model.head, "v6/v6_best.pt")]:
        state = torch.load(root / filename, map_location="cpu", weights_only=True)
        module.load_state_dict(state["weights"], strict=True)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT.with_suffix(".part")
    torch.save(model.state_dict(), tmp)
    restored = UAFNet.load(tmp)
    for k, v in restored.state_dict().items():
        torch.testing.assert_close(v.cpu(), model.state_dict()[k], rtol=0, atol=0)
    tmp.replace(CHECKPOINT)
    print(CHECKPOINT.name, sum(p.numel() for p in model.parameters()), "parameters")


if __name__ == "__main__":
    export()
