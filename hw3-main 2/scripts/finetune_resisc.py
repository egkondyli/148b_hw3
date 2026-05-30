"""§4 — Compare full FT, LoRA, and linear probe on RESISC45.

Usage:
    uv run python scripts/finetune_resisc.py --config configs/lora_resisc.yaml \\
        --method lora --rank 8 --pretrained runs/clip_eurosat/best.pt

Run once per method (and once per rank for the rank sweep), then collect the
metrics.json files for the comparison table / plot.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from basics.lora import apply_lora_to_attention
from basics.vit import ViT
from vlm.data import build_resisc45_loaders

NUM_CLASSES = 45


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--method", choices=["linear_probe", "lora", "full_ft"], required=True)
    p.add_argument("--rank", type=int, default=8, help="LoRA rank (only for --method lora)")
    p.add_argument("--alpha", type=float, default=16.0, help="LoRA alpha (only for --method lora)")
    p.add_argument(
        "--pretrained",
        type=Path,
        required=True,
        help="Path to CLIP-pretrained ViT checkpoint from §3",
    )
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_pretrained_vit(path: Path, cfg: dict, device: str) -> ViT:
    vit = ViT(
        img_size=cfg.get("img_size", 64),
        patch_size=cfg.get("patch_size", 8),
        d_model=cfg.get("d_model", 384),
        num_heads=cfg.get("num_heads", 6),
        num_blocks=cfg.get("num_blocks", 6),
        dropout=cfg.get("dropout", 0.1),
    )
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt["vit"] if isinstance(ckpt, dict) and "vit" in ckpt else ckpt
    vit.load_state_dict(state)
    return vit.to(device)


def train_and_eval(
    vit: ViT,
    head: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_dl,
    test_dl,
    num_epochs: int,
    device: str,
) -> float:
    criterion = nn.CrossEntropyLoss()
    for _ in range(num_epochs):
        vit.train()
        head.train()
        for images, labels in train_dl:
            images, labels = images.to(device), labels.to(device)
            logits = head(vit(images))
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    vit.eval()
    head.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in test_dl:
            images, labels = images.to(device), labels.to(device)
            logits = head(vit(images))
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.numel()
    return correct / max(total, 1)


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.output_dir is None:
        args.output_dir = Path("runs") / f"resisc_{args.method}_rank{args.rank}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    # 1. Data. ASSUMPTION: build_resisc45_loaders(img_size, batch_size) -> (train, test).
    train_dl, test_dl = build_resisc45_loaders(
        img_size=cfg.get("img_size", 64),
        batch_size=cfg.get("batch_size", 128),
    )

    # 2. Load CLIP-pretrained ViT.
    vit = load_pretrained_vit(args.pretrained, cfg, device)
    d_model = vit.d_model

    # 3. Apply the chosen adaptation.
    if args.method == "linear_probe":
        for p in vit.parameters():
            p.requires_grad_(False)
    elif args.method == "lora":
        for p in vit.parameters():
            p.requires_grad_(False)
        apply_lora_to_attention(vit, rank=args.rank, alpha=args.alpha)
        vit.to(device)
    elif args.method == "full_ft":
        for p in vit.parameters():
            p.requires_grad_(True)

    head = nn.Linear(d_model, NUM_CLASSES).to(device)

    trainable_params = [p for p in vit.parameters() if p.requires_grad] + list(
        head.parameters()
    )
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.get("lr", 3e-4),
        weight_decay=cfg.get("weight_decay", 0.1),
    )

    # 4. Train + track metrics.
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    test_acc = train_and_eval(
        vit, head, optimizer, train_dl, test_dl, cfg.get("num_epochs", 10), device
    )
    wall_clock = time.time() - start
    peak_mem_gb = (
        torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    )

    if args.method == "full_ft":
        num_trainable = sum(p.numel() for p in vit.parameters()) + sum(
            p.numel() for p in head.parameters()
        )
    else:
        num_trainable = sum(p.numel() for p in trainable_params)

    metrics = {
        "method": args.method,
        "rank": args.rank if args.method == "lora" else None,
        "alpha": args.alpha if args.method == "lora" else None,
        "test_accuracy": test_acc,
        "num_trainable_params": int(num_trainable),
        "peak_memory_gb": peak_mem_gb,
        "wall_clock_sec": wall_clock,
    }

    # 5. Save metrics.
    with open(args.output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"{args.method:12s} | acc={test_acc:.4f} | "
        f"trainable={num_trainable:,} | mem={peak_mem_gb:.2f}GB | "
        f"time={wall_clock:.1f}s"
    )
    print(f"metrics written to {args.output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
