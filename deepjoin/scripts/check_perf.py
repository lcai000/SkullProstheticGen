from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

# LogDict.npy contains a defaultdict whose factory was saved while train.py was
# running as __main__. Pickle therefore expects __main__.dd to exist on load.
def dd():
    return []

experiment_dir = Path(__file__).resolve().parents[1] / "experiments/skulls"
d = np.load(
    experiment_dir / "LogDict.npy",
    allow_pickle=True,
).item()

with open(experiment_dir / "specs.json") as f:
    specs = json.load(f)

# train.py records one value per batch/chunk, rather than one per epoch.
# Average those values to obtain comparable epoch-level curves.
last_epoch = max(d["epoch"])
val_every = specs["ValEvery"]
val_epochs = np.arange(val_every, last_epoch + 1, val_every)
train_loss = np.asarray(d["train_loss_total"], dtype=float)
val_loss = np.asarray(d["val_loss_total"], dtype=float)
train_batches = len(train_loss) // last_epoch
val_batches = len(val_loss) // len(val_epochs)
train_means = train_loss.reshape(last_epoch, train_batches).mean(axis=1)
val_means = val_loss.reshape(len(val_epochs), val_batches).mean(axis=1)

print("epoch\ttrain_loss\tval_loss")
for epoch, val_mean in zip(val_epochs, val_means):
    print(f"{epoch}\t{train_means[epoch - 1]:.6f}\t{val_mean:.6f}")

# Create the plot
plt.figure(figsize=(10, 6))
plt.plot(np.arange(1, last_epoch + 1), train_means, label='Training Loss')
plt.plot(val_epochs, val_means, label='Validation Loss', marker='s')

# Add labels, title, and styling
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Training vs Validation Loss Over Epochs', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

# Show the graph
plt.tight_layout()
plt.show()
