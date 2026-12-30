import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from baseline import Autoencoder, image_tensor, score_map

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "artifacts/models"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = ["cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut"]
IMAGE_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 10
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

class SimpleGoodDataset(Dataset):
    def __init__(self, paths, size=256):
        self.paths = paths
        self.size = size
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return image_tensor(im.convert("RGB"), self.size)

def train_category(cat):
    good_paths = sorted((DATA_DIR / cat / "train" / "good").glob("*.png"))
    if not good_paths:
        print(f"⚠️ 找不到 data/{cat}/train/good/*.png，跳過！")
        return

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(good_paths))
    split = int(len(good_paths) * 0.8)
    train_paths = [good_paths[i] for i in idx[:split]]
    val_paths = [good_paths[i] for i in idx[split:]]

    train_loader = DataLoader(SimpleGoodDataset(train_paths, IMAGE_SIZE), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SimpleGoodDataset(val_paths, IMAGE_SIZE), batch_size=BATCH_SIZE, shuffle=False)

    model = Autoencoder().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    best_val = float("inf")
    weight_path = OUT_DIR / f"{cat}_ae.pt"

    print(f"\n🚀 開始訓練 [{cat}]（訓練 {len(train_paths)} 張 / 驗證 {len(val_paths)} 張）...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t_loss = 0.0
        for x in train_loader:
            x = x.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), x)
            loss.backward()
            optimizer.step()
            t_loss += loss.item() * len(x)

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for x in val_loader:
                x = x.to(DEVICE)
                v_loss += criterion(model(x), x).item() * len(x)

        tl, vl = t_loss / len(train_paths), v_loss / len(val_paths)
        print(f"  Epoch {epoch:02d}/{EPOCHS} | train_loss: {tl:.5f} | val_loss: {vl:.5f}")
        if vl < best_val:
            best_val = vl
            torch.save(model.state_dict(), weight_path)

    # 使用與 app.py 完全相同的 score_map 計算 threshold 與 heatmap_max
    model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
    model.to("cpu").eval()
    val_scores, val_max_errs = [], []
    with torch.no_grad():
        for p in val_paths:
            with Image.open(p) as im:
                x = image_tensor(im.convert("RGB"), IMAGE_SIZE).unsqueeze(0)
            recon = model(x)
            score, err = score_map(x, recon)
            val_scores.append(score.item())
            val_max_errs.append(err.max().item())

    threshold = float(np.percentile(val_scores, 95))
    heatmap_max = float(max(np.percentile(val_max_errs, 95), threshold * 2.0, 1e-6))

    calib_path = OUT_DIR / f"{cat}_calibration.json"
    with open(calib_path, "w") as f:
        json.dump({
            "category": cat,
            "image_size": IMAGE_SIZE,
            "threshold": threshold,
            "heatmap_max": heatmap_max
        }, f, indent=2)

    print(f"✅ [{cat}] 完成！門檻值: {threshold:.6f} | heatmap_max: {heatmap_max:.6f}")

if __name__ == "__main__":
    print(f"使用裝置: {DEVICE}")
    for c in CATEGORIES:
        train_category(c)