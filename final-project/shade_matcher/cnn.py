"""Deep model: MobileNetV3-Small (ImageNet-pretrained) fine-tuned to predict skin color in CIE L*a*b*.

Input:  a 128x128 face crop (with some background) from a photo with simulated lighting/camera shifts.
Target: the skin color of the ORIGINAL (unshifted) photo, same target as the tabular models.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from .augment import random_shift
from .colors import delta_e

CROP = 128
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def face_crop(rgb01, pts, size=CROP, scale=1.4):
    """Square crop around the landmarks, enlarged by `scale` so some background is visible."""
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * scale / 2
    h, w = rgb01.shape[:2]
    a, b = int(round(cx - half)), int(round(cy - half))
    s = int(round(2 * half))
    pad = max(0, -a, -b, a + s - w, b + s - h)
    img = np.pad(rgb01, ((pad, pad), (pad, pad), (0, 0)), mode="edge") if pad else rgb01
    crop = img[b + pad:b + pad + s, a + pad:a + pad + s]
    return cv2.resize(crop.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)


def to_tensor(rgb01):
    x = (rgb01.astype(np.float32) - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class ShiftedFaces(Dataset):
    """Training: a fresh random lighting shift every time a face is drawn.
    Validation: fixed shifts (seeded) so scores are comparable between epochs."""

    def __init__(self, crops, targets, y_mean, y_std, train=True, n_fixed=4, seed=0):
        self.crops, self.train = crops, train
        self.y = ((targets - y_mean) / np.maximum(y_std, 1e-6)).astype(np.float32)
        self.items = [(i, None) for i in range(len(crops))]
        if not train:
            rng = np.random.default_rng(seed)
            self.items = [(i, None) for i in range(len(crops))] + [
                (i, rng.integers(1 << 31)) for i in range(len(crops)) for _ in range(n_fixed)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, s = self.items[k]
        img = self.crops[i].astype(np.float32) / 255.0
        if self.train:
            rng = np.random.default_rng()
            if rng.random() < 0.85:
                img = random_shift(img, rng)[0]
            if rng.random() < 0.5:
                img = img[:, ::-1]
        elif s is not None:
            img = random_shift(img, np.random.default_rng(s))[0]
        return to_tensor(img), torch.from_numpy(self.y[i])


def build_model(pretrained=True):
    m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 3)
    return m


@torch.no_grad()
def predict(model, crops01, y_mean, y_std, device, batch=128):
    """crops01: list/array of HxWx3 float crops in [0,1]. Returns (n,3) Lab."""
    model.eval()
    out = []
    for i in range(0, len(crops01), batch):
        x = torch.stack([to_tensor(c) for c in crops01[i:i + batch]]).to(device)
        out.append(model(x).cpu().numpy())
    return np.concatenate(out) * y_std + y_mean


def train(model, train_ds, val_ds, y_mean, y_std, device, epochs=20, lr=1e-3, batch=64,
          workers=2, log=print):
    """AdamW + cosine schedule, MSE on normalized Lab. Keeps the epoch with the lowest
    validation mean CIEDE2000 (checked on FFHQ validation faces only)."""
    from torch.utils.data import DataLoader
    batch = min(batch, len(train_ds))
    tl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=workers, drop_last=True)
    vl = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=workers)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()
    hist, best, best_state = [], np.inf, None
    for ep in range(1, epochs + 1):
        model.train(); tot, n = 0.0, 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
            tot += loss.item() * len(x); n += len(x)
        sched.step()
        model.eval(); preds, trues, vloss, vn = [], [], 0.0, 0
        with torch.no_grad():
            for x, y in vl:
                p = model(x.to(device)).cpu()
                vloss += loss_fn(p, y).item() * len(x); vn += len(x)
                preds.append(p.numpy()); trues.append(y.numpy())
        P = np.concatenate(preds) * y_std + y_mean
        T = np.concatenate(trues) * y_std + y_mean
        vde = float(np.mean(delta_e(P, T)))
        hist.append({"epoch": ep, "train_loss": tot / n, "val_loss": vloss / vn, "val_mean_dE": vde})
        log(f"epoch {ep:2d}  train_loss {tot / n:.4f}  val_loss {vloss / vn:.4f}  val_mean_dE {vde:.2f}")
        if vde < best:
            best, best_state = vde, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist
