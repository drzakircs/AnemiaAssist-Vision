from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn.functional import interpolate
from torch.utils.data import DataLoader, Dataset

SIZE = 256


class Block(nn.Sequential):
    def __init__(self, cin: int, cout: int):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU())


class TinyUNet(nn.Module):
    """RGB tile in; one RBC foreground logit per pixel out."""
    def __init__(self):
        super().__init__()
        self.enc1, self.enc2, self.middle = Block(3, 8), Block(8, 16), Block(16, 32)
        self.dec2, self.dec1, self.head = Block(48, 16), Block(24, 8), nn.Conv2d(8, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        z = self.middle(self.pool(e2))
        z = self.dec2(torch.cat([interpolate(z, scale_factor=2., mode="nearest"), e2], 1))
        z = self.dec1(torch.cat([interpolate(z, scale_factor=2., mode="nearest"), e1], 1))
        return self.head(z)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_manifest(path: Path, check_splits=("train", "val", "test")):
    required = {"image", "mask", "group_id", "parent_image_id", "split",
                "image_sha256", "mask_sha256", "source_doi"}
    owners, parents, digest_splits, rows = {}, {}, {}, []
    base = path.absolute().parent.resolve()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Manifest requires {sorted(required)}")
        for row in reader:
            if not all(isinstance(row.get(k), str) and row[k].strip() for k in required):
                raise ValueError("Missing manifest value")
            row = {k: row[k].strip() for k in required}
            split = row["split"]
            if split not in ("train", "val", "test"):
                raise ValueError(f"Unknown split: {split}")
            for key, registry in (("group_id", owners), ("parent_image_id", parents),
                                  ("image_sha256", digest_splits)):
                value = row[key].lower() if key == "image_sha256" else row[key]
                if registry.setdefault(value, split) != split:
                    raise ValueError(f"{key} crosses splits")
            if split in check_splits:
                for key in ("image", "mask"):
                    p = (base / row[key]).resolve()
                    if Path(row[key]).is_absolute() or not p.is_relative_to(base) or not p.is_file():
                        raise ValueError(f"Invalid local relative path: {row[key]}")
                    if sha256(p) != row[f"{key}_sha256"].lower():
                        raise ValueError(f"{key} hash mismatch: {p}")
                    row[key] = p
            rows.append(row)
    if set(r["split"] for r in rows) != {"train", "val", "test"}:
        raise ValueError("Non-empty train, val, and test splits are required")
    return rows


class Tiles(Dataset):
    # Input must already be native or prepared 256x256 tiles, never a resized whole smear.
    def __init__(self, rows, split):
        self.rows = [r for r in rows if r["split"] == split]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(row["image"]) as image, Image.open(row["mask"]) as mask:
            if image.size != (SIZE, SIZE) or mask.size != image.size:
                raise ValueError(f"Images and masks must be aligned {SIZE}x{SIZE} tiles")
            if mask.mode not in ("1", "L"):
                raise ValueError("Supply binary foreground masks, not RGB annotations")
            x = np.array(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255
            y = np.array(mask.convert("L"), dtype=np.uint8)
        if not np.isin(y, [0, 255]).all():
            raise ValueError("Binary masks must contain only 0 and 255")
        return torch.from_numpy(x.copy()), torch.from_numpy((y[None] == 255).astype(np.float32))


def batch_loss(logits, y):
    p = torch.sigmoid(logits)
    bce = nn.functional.binary_cross_entropy_with_logits(logits, y)
    dice = (2 * (p*y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + 1 - dice.mean()


@torch.no_grad()
def score(model, loader):
    # Per-tile averages are descriptive; reports need parent/patient aggregation.
    model.eval()
    dice, iou, count = 0., 0., 0
    for x, y in loader:
        a, b = model(x) >= 0, y.bool()
        intersection = (a & b).sum((1, 2, 3))
        mass = a.sum((1, 2, 3)) + b.sum((1, 2, 3))
        union = (a | b).sum((1, 2, 3))
        dice += torch.where(mass > 0, 2. * intersection / mass.clamp_min(1), 1.).sum().item()
        iou += torch.where(union > 0, 1. * intersection / union.clamp_min(1), 1.).sum().item()
        count += len(x)
    return {"tile_dice": dice/count, "tile_iou": iou/count, "n_tiles": count}


def fit(rows, output, epochs=3, batch=4, seed=17, provenance="research"):
    torch.manual_seed(seed)
    m = TinyUNet()
    train = DataLoader(Tiles(rows, "train"), batch_size=batch, shuffle=True)
    val = DataLoader(Tiles(rows, "val"), batch_size=batch)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    best = -1.
    output.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs+1):
        m.train()
        for x, y in train:
            loss = batch_loss(m(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        v = score(m, val)
        print(json.dumps({"epoch": epoch, "provenance": provenance, "validation": v}), flush=True)
        if v["tile_dice"] > best:
            best = v["tile_dice"]
            torch.save({"model": m.state_dict(), "epoch": epoch,
                        "provenance": provenance}, output / "tiny_unet.pt")
    return output / "tiny_unet.pt"


def load(path):
    record = torch.load(path, map_location="cpu", weights_only=True)
    m = TinyUNet().eval()
    m.load_state_dict(record["model"])
    return m, record["provenance"]


def export_onnx(checkpoint, dest):
    import onnx
    import onnxruntime as ort
    m, provenance = load(checkpoint)
    example = torch.linspace(0, 1, 3*SIZE*SIZE).reshape(1, 3, SIZE, SIZE)
    if provenance != "research":
        raise ValueError("Refuse to export synthetic smoke weights for display")
    torch.onnx.export(m, example, dest, opset_version=17, dynamo=False,
                      input_names=["rgb"], output_names=["logits"])
    onnx.checker.check_model(str(dest))
    result = ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"]).run(
        ["logits"], {"rgb": example.numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(result, m(example).numpy(), atol=2e-5, rtol=2e-4)
    print(json.dumps({"onnx_bytes": dest.stat().st_size, "onnx_cpu_parity": True,
                      "browser_runtime_verified": False}))


def smoke():
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        rng = np.random.default_rng(17)
        keys = ["image", "mask", "group_id", "parent_image_id", "split", "image_sha256",
                "mask_sha256", "source_doi"]
        with (base/"manifest.csv").open("w", newline="", encoding="utf-8") as handle:
            w = csv.DictWriter(handle, fieldnames=keys)
            w.writeheader()
            for i in range(12):
                mask = Image.new("L", (SIZE,SIZE))
                draw = ImageDraw.Draw(mask)
                for _ in range(12):
                    x, y = rng.integers(4, 225, size=2)
                    r = int(rng.integers(5, 15))
                    draw.ellipse((int(x), int(y), int(x)+2*r, int(y)+2*r), fill=255)
                alpha = np.array(mask, dtype=np.float32)[...,None]/255
                noise = rng.integers(0, 35, size=(SIZE,SIZE,3), dtype=np.uint8)
                rgb = (np.array([201,189,184])-alpha*np.array([5,100,87])+noise).astype(np.uint8)
                p, q = base/f"img{i}.png", base/f"mask{i}.png"
                Image.fromarray(rgb).save(p); mask.save(q)
                w.writerow(dict(image=p.name,mask=q.name,group_id=f"group{i}",parent_image_id=f"parent{i}",
                                split="train" if i<8 else ("val" if i<10 else "test"),
                                image_sha256=sha256(p),mask_sha256=sha256(q),source_doi="synthetic-only"))
        path=base/"manifest.csv"
        rows = read_manifest(path)
        m = TinyUNet()
        assert m(torch.zeros(1, 3, SIZE, SIZE)).shape == (1, 1, SIZE, SIZE)
        assert sum(p.numel() for p in m.parameters()) == 29761
        c = fit(rows, base/"out", epochs=1, batch=2, provenance="synthetic-only")
        m, provenance = load(c)
        result = score(m, DataLoader(Tiles(rows,"test"),batch_size=2))
        assert provenance == "synthetic-only" and result["n_tiles"] == 2
        assert 0 <= result["tile_dice"] <= 1 and 0 <= result["tile_iou"] <= 1
        try:
            export_onnx(c, base/"must-not-exist.onnx")
        except (ValueError, ModuleNotFoundError):
            pass
        assert not (base/"must-not-exist.onnx").exists()
        print(json.dumps({"smoke": "passed", "parameters": 29761,
                          "evidence": "synthetic pipeline test only", "test": result}))


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("smoke")
    train = s.add_parser("train")
    train.add_argument("manifest", type=Path); train.add_argument("output", type=Path)
    train.add_argument("--epochs", type=int, default=10); train.add_argument("--batch", type=int, default=4)
    test = s.add_parser("evaluate")
    test.add_argument("manifest", type=Path); test.add_argument("checkpoint", type=Path)
    exp = s.add_parser("export")
    exp.add_argument("checkpoint",type=Path); exp.add_argument("onnx",type=Path)
    a = p.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if a.cmd == "smoke": smoke()
    elif a.cmd == "train":
        if a.epochs < 1 or a.batch < 1: p.error("positive epochs and batch required")
        rows = read_manifest(a.manifest, ("train", "val"))
        if any(r["source_doi"] != "10.17632/hms3sjzt7f.1" for r in rows):
            p.error("train only on the approved AneRBC v1 research manifest")
        fit(rows, a.output, a.epochs, a.batch)
    elif a.cmd == "evaluate":
        m, provenance = load(a.checkpoint)
        rows=read_manifest(a.manifest, ("test",))
        if provenance != "research" or any(r["source_doi"] != "10.17632/hms3sjzt7f.1" for r in rows):
            p.error("held-out research evaluation requires AneRBC and a research checkpoint")
        print(json.dumps(score(m, DataLoader(Tiles(rows,"test"),batch_size=4))))
    else: export_onnx(a.checkpoint, a.onnx)


if __name__ == "__main__":
    main()
