import numpy as np
from pathlib import Path


# LogDict.npy contains a defaultdict whose factory was saved while train.py was
# running as __main__. Pickle therefore expects __main__.dd to exist on load.
def dd():
    return []


d = np.load(
    Path(__file__).resolve().parents[1] / "experiments/skulls/LogDict.npy",
    allow_pickle=True,
).item()

for key in sorted(d):
    if key in ("epoch", "train_loss_total", "val_loss_total"):
        print(key, d[key][-10:])
