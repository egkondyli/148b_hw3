"""§3 — CLIP-style pretraining on EuroSAT.

Usage:
    uv run python scripts/pretrain_clip.py --config configs/clip_eurosat.yaml
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import yaml

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from basics.text_encoder import FrozenTextEncoder
from basics.vit import ViT
from vlm.clip import ProjectionHeads, clip_loss
from vlm.data import EUROSAT_CLASSES, build_eurosat_loaders


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("runs/clip_eurosat"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--wandb", action="store_true", help="Log to W&B")
    return p.parse_args()


@torch.no_grad()
def compute_zeroshot_accuracy(
    vit: ViT,
    heads: ProjectionHeads,
    text_encoder: FrozenTextEncoder,
    loader,
    class_names: list[str],
    device: str,
) -> float:
    """Standard CLIP zero-shot recipe: encode the class-template prompts once,
    then for each image predict the class with highest cosine similarity.

    NOTE: This mirrors vlm.eval.zeroshot_classification_accuracy; swap in the
    repo helper if its signature matches.
    """
    vit.eval()
    heads.eval()

    prompts = [f"a satellite image of {name}" for name in class_names]
    text_embeds = text_encoder(prompts)  # (num_classes, d_text)
    # Project text prompts into the shared space (L2-normalized inside heads).
    _, class_proj = heads(
        torch.zeros(len(prompts), vit.d_model, device=device), text_embeds.to(device)
    )  # (num_classes, d_proj)

    correct = total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device) if torch.is_tensor(labels) else labels
        image_embeds = vit(images)  # (B, d_model)
        img_proj, _ = heads(
            image_embeds, torch.zeros(images.size(0), text_embeds.size(-1), device=device)
        )  # (B, d_proj)
        sims = img_proj @ class_proj.t()  # (B, num_classes)
        preds = sims.argmax(dim=-1)
        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels, device=device)
        correct += (preds == labels).sum().item()
        total += labels.numel()
    return correct / max(total, 1)


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    if args.wandb:
        import wandb

        wandb.init(project="hw3-clip-eurosat", config=cfg)

    # 1. Data: build_eurosat_loaders yields (image, caption) for train and
    #    (image, label) for val/test (val/test used for zero-shot accuracy).
    # ASSUMPTION: build_eurosat_loaders(img_size, batch_size) -> (train, val, test).
    train_dl, val_dl, _test_dl = build_eurosat_loaders(
        img_size=cfg.get("img_size", 64),
        batch_size=cfg.get("batch_size", 256),
    )

    # 2. ViT image encoder + frozen text encoder.
    vit = ViT(
        img_size=cfg.get("img_size", 64),
        patch_size=cfg.get("patch_size", 8),
        d_model=cfg.get("d_model", 384),
        num_heads=cfg.get("num_heads", 6),
        num_blocks=cfg.get("num_blocks", 6),
        dropout=cfg.get("dropout", 0.1),
    ).to(device)

    text_encoder = FrozenTextEncoder(
        cfg.get("text_model", "sentence-transformers/all-MiniLM-L6-v2")
    ).to(device)
    text_encoder.eval()

    # 3. Projection heads + learnable temperature (init to ln(1/0.07)).
    heads = ProjectionHeads(
        d_image=cfg.get("d_model", 384),
        d_text=cfg.get("d_text", 384),
        d_proj=cfg.get("d_proj", 256),
    ).to(device)
    logit_scale = torch.nn.Parameter(
        torch.tensor(math.log(1.0 / 0.07), device=device)
    )

    # 4. AdamW + cosine LR schedule (linear warmup -> cosine decay).
    num_epochs = cfg.get("num_epochs", 20)
    lr = cfg.get("lr", 3e-4)
    weight_decay = cfg.get("weight_decay", 0.1)
    optimizer = torch.optim.AdamW(
        list(vit.parameters()) + list(heads.parameters()) + [logit_scale],
        lr=lr,
        weight_decay=weight_decay,
    )
    steps_per_epoch = max(len(train_dl), 1)
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = cfg.get("warmup_steps", max(1, total_steps // 20))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 5. Train.
    train_losses: list[float] = []
    val_accs: list[float] = []
    best_acc = -1.0
    max_logit_scale = math.log(100.0)

    for epoch in range(num_epochs):
        vit.train()
        heads.train()
        epoch_loss = 0.0
        n_batches = 0

        for images, captions in train_dl:
            images = images.to(device)
            image_embeds = vit(images)  # (B, d_model)
            with torch.no_grad():
                text_embeds = text_encoder(list(captions))  # (B, d_text)

            img_proj, txt_proj = heads(image_embeds, text_embeds.to(device))
            loss = clip_loss(img_proj, txt_proj, logit_scale)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            # Clamp temperature to prevent runaway growth.
            with torch.no_grad():
                logit_scale.clamp_(max=max_logit_scale)

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        val_acc = compute_zeroshot_accuracy(
            vit, heads, text_encoder, val_dl, list(EUROSAT_CLASSES), device
        )
        train_losses.append(avg_loss)
        val_accs.append(val_acc)

        print(
            f"epoch {epoch + 1:02d}/{num_epochs} | "
            f"train_loss={avg_loss:.4f} | zeroshot_val_acc={val_acc:.4f} | "
            f"logit_scale={logit_scale.item():.3f}"
        )
        if args.wandb:
            wandb.log(
                {
                    "epoch": epoch + 1,
                    "train_loss": avg_loss,
                    "zeroshot_val_acc": val_acc,
                    "logit_scale": logit_scale.item(),
                }
            )

        # 6. Save best checkpoint (ViT state is what §4/§5 reload).
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "vit": vit.state_dict(),
                    "heads": heads.state_dict(),
                    "logit_scale": logit_scale.detach().cpu(),
                    "epoch": epoch + 1,
                    "val_acc": val_acc,
                    "config": cfg,
                },
                args.output_dir / "best.pt",
            )

    # Curves (deliverable: training-loss + zero-shot val-accuracy plots).
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(range(1, num_epochs + 1), train_losses, marker="o")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("train loss")
    ax[0].set_title("CLIP training loss")
    ax[1].plot(range(1, num_epochs + 1), val_accs, marker="o", color="tab:green")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("zero-shot val accuracy")
    ax[1].set_title("Zero-shot validation accuracy")
    fig.tight_layout()
    fig.savefig(args.output_dir / "clip_curves.png", dpi=150)

    with open(args.output_dir / "history.json", "w") as f:
        json.dump(
            {"train_loss": train_losses, "val_acc": val_accs, "best_acc": best_acc}, f, indent=2
        )

    print(f"best zero-shot val accuracy = {best_acc:.4f}")
    print(f"checkpoint + curves written to {args.output_dir}")


if __name__ == "__main__":
    main()
