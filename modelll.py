import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np

CSV_PATH   = "./landmark_data.csv"
SAVE_PATH  = "best_landmark_model.pth"
EPOCHS     = 500
BATCH_SIZE = 32
LR         = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

class LandmarkDataset(Dataset):
    def __init__(self, csv_path):
        df           = pd.read_csv(csv_path)
        self.classes = sorted(df["label"].unique().tolist())
        label_map    = {name: i for i, name in enumerate(self.classes)}

        feature_cols    = [c for c in df.columns if c != "label"]
        self.X          = torch.tensor(df[feature_cols].values, dtype=torch.float32)
        self.y          = torch.tensor([label_map[l] for l in df["label"]], dtype=torch.long)

        self.input_size = self.X.shape[1]

        self.mean = self.X.mean(0)
        self.std  = self.X.std(0) + 1e-8
        self.X    = (self.X - self.mean) / self.std

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

dataset     = LandmarkDataset(CSV_PATH)
class_names = dataset.classes
num_classes = len(class_names)
input_size  = dataset.input_size

print(f"\n{'─'*50}")
print(f"  Input size : {input_size} ({'two-hand' if input_size == 126 else 'single-hand'})")
print(f"  Classes    : {num_classes}")
print(f"\n  {'CLASS':<15} {'SAMPLES':>8}")
print(f"  {'─'*25}")

labels_all = dataset.y.numpy()
counts     = np.bincount(labels_all, minlength=num_classes)
for i, name in enumerate(class_names):
    flag = "  " if counts[i] < 100 else ""
    print(f"  {name:<15} {counts[i]:>8}{flag}")
print(f"{'─'*50}\n")

train_size = int(0.85 * len(dataset))
val_size   = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size],
                                 generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)


class LandmarkMLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256),  
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)

model = LandmarkMLP(input_size, num_classes).to(device)

criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                  patience=10, factor=0.5)
best_acc         = -1.0
no_improve_count = 0
EARLY_STOP       = 20

for epoch in range(EPOCHS):

    model.train()
    correct = total = 0
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        out  = model(X)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        correct += (out.argmax(1) == y).sum().item()
        total   += y.size(0)
    train_acc = 100 * correct / total

    model.eval()
    class_correct = np.zeros(num_classes)
    class_total   = np.zeros(num_classes)
    with torch.no_grad():
        for X, y in val_loader:
            X, y  = X.to(device), y.to(device)
            preds = model(X).argmax(1)
            for label, pred in zip(y, preds):
                class_correct[label.item()] += (pred == label).item()
                class_total[label.item()]   += 1

    val_acc = 100 * class_correct.sum() / class_total.sum()
    scheduler.step(val_acc)

    print(f"Epoch {epoch+1:03d}/{EPOCHS} | Train: {train_acc:.1f}% | "
          f"Val: {val_acc:.1f}% | Best: {max(best_acc,0):.1f}%")

    if val_acc > best_acc:
        best_acc         = val_acc
        no_improve_count = 0

        torch.save({
            "model_state":  model.state_dict(),
            "class_names":  class_names,
            "input_size":   input_size,   
            "mean":         dataset.mean,
            "std":          dataset.std,
            "best_val_acc": best_acc,
            "epoch":        epoch + 1,
        }, SAVE_PATH)

        print(f"   Saved! Per-class:")
        for i, name in enumerate(class_names):
            acc = 100 * class_correct[i] / (class_total[i] + 1e-6)
            bar = "█" * int(acc // 5) + "░" * (20 - int(acc // 5))
            print(f"     {name:>12s}: [{bar}] {acc:.1f}%")
        print()
    else:
        no_improve_count += 1
        print(f"  ↔  No improvement ({no_improve_count}/{EARLY_STOP})\n")


print(f"\n Done. Best Val Acc: {best_acc:.2f}%")