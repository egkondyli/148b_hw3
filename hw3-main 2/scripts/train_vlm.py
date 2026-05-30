"""§5 — VLM training on CLEVR.

Usage:
    uv run python scripts/train_vlm.py --config configs/vlm_clevr.yaml \\
        --injection all_patches --mask-mode image_bidir --freeze-config A
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from basics.lora import LoRALinear
from basics.vit import ViT
from vlm.data import build_clevr_loaders
from vlm.eval import batch_clevr_accuracy
from vlm.model import VisionLanguageModel
from vlm.projector import VisionLanguageProjector

DECODER_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
IMAGE_TOKEN = "<image>"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument(
        "--pretrained-vit",
        type=Path,
        required=True,
        help="Path to CLIP-pretrained ViT checkpoint from §3",
    )
    p.add_argument(
        "--injection",
        choices=["cls", "all_patches", "interleaved"],
        default="all_patches",
    )
    p.add_argument("--mask-mode", choices=["causal", "image_bidir"], default="causal")
    p.add_argument(
        "--freeze-config",
        choices=["A", "B", "C", "D"],
        default="A",
        help="A=projector only, B=+decoder LoRA, C=+full decoder, D=all three.",
    )
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_pretrained_vit(path: Path, cfg: dict) -> ViT:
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
    return vit


def wrap_decoder_lora(decoder: nn.Module, rank: int, alpha: float) -> None:
    """Wrap SmolLM2 q_proj / v_proj nn.Linear layers directly with LoRALinear.

    apply_lora_to_attention from §4 only targets basics.model.Head, so for the
    HF decoder we walk its module tree ourselves (writeup §5.6 note).
    """
    for module in decoder.modules():
        for attr in ("q_proj", "v_proj"):
            child = getattr(module, attr, None)
            if isinstance(child, nn.Linear):
                setattr(module, attr, LoRALinear(child, rank, alpha))


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.output_dir is None:
        args.output_dir = (
            Path("runs")
            / f"vlm_{args.injection}_{args.mask_mode}_{args.freeze_config}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    # 1. Decoder + tokenizer (bf16, FlashAttention-2).
    decoder = AutoModelForCausalLM.from_pretrained(
        DECODER_NAME,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    tokenizer = AutoTokenizer.from_pretrained(DECODER_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    image_token_id = None
    if args.injection == "interleaved":
        tokenizer.add_special_tokens({"additional_special_tokens": [IMAGE_TOKEN]})
        decoder.resize_token_embeddings(len(tokenizer))
        image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)

    # 2. Data. ASSUMPTION: build_clevr_loaders(tokenizer, img_size, batch_size,
    #    injection, image_token=...) -> (train, val); each batch is a dict with
    #    keys: images, input_ids, attention_mask, labels. Adjust to your loader.
    train_dl, val_dl = build_clevr_loaders(
        tokenizer=tokenizer,
        img_size=cfg.get("img_size", 64),
        batch_size=cfg.get("batch_size", 32),
        injection=args.injection,
        image_token=IMAGE_TOKEN,
    )

    # 3. ViT + projector + VLM.
    vit = load_pretrained_vit(args.pretrained_vit, cfg)
    projector = VisionLanguageProjector(
        d_image=cfg.get("d_model", 384),
        d_decoder=decoder.config.hidden_size,
        expansion=cfg.get("projector_expansion", 4),
    )
    model = VisionLanguageModel(
        vit=vit,
        decoder=decoder,
        tokenizer=tokenizer,
        projector=projector,
        image_token_id=image_token_id,
    ).to(device)

    # 4. Freeze configuration.
    set_requires_grad(model.vit, False)  # encoder frozen in A/B/C
    set_requires_grad(model.projector, True)  # projector always trained
    if args.freeze_config == "A":
        set_requires_grad(model.decoder, False)
    elif args.freeze_config == "B":
        set_requires_grad(model.decoder, False)
        wrap_decoder_lora(model.decoder, rank=cfg.get("lora_rank", 8), alpha=cfg.get("lora_alpha", 16.0))
        model.to(device)
    elif args.freeze_config == "C":
        set_requires_grad(model.decoder, True)
    elif args.freeze_config == "D":
        set_requires_grad(model.vit, True)
        set_requires_grad(model.decoder, True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    num_trainable = sum(p.numel() for p in trainable)
    optimizer = torch.optim.AdamW(
        trainable, lr=cfg.get("lr", 1e-4), weight_decay=cfg.get("weight_decay", 0.0)
    )

    # 5. Train with bf16 gradient accumulation.
    num_steps = cfg.get("num_steps", 2000)
    grad_accum = cfg.get("grad_accum_steps", 1)
    eval_every = cfg.get("eval_every", 500)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def batch_to_device(batch: dict) -> dict:
        return {
            k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()
        }

    history: list[dict] = []
    best_acc = -1.0
    model.train()
    step = 0
    optimizer.zero_grad()
    data_iter = iter(train_dl)

    while step < num_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_dl)
            batch = next(data_iter)
        batch = batch_to_device(batch)

        outputs = model(
            images=batch["images"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            injection=args.injection,
            mask_mode=args.mask_mode,
        )
        loss = outputs.loss / grad_accum
        loss.backward()

        if (step + 1) % grad_accum == 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
        else:
            grad_norm = torch.tensor(0.0)

        if (step + 1) % 50 == 0:
            print(
                f"step {step + 1:5d}/{num_steps} | "
                f"loss={loss.item() * grad_accum:.4f} | grad_norm={float(grad_norm):.3f}"
            )

        if (step + 1) % eval_every == 0 or (step + 1) == num_steps:
            # ASSUMPTION: batch_clevr_accuracy(model, loader, tokenizer, device,
            #   injection, mask_mode, max_examples) -> float exact-match accuracy.
            model.eval()
            with torch.no_grad():
                val_acc = batch_clevr_accuracy(
                    model,
                    val_dl,
                    tokenizer,
                    device,
                    injection=args.injection,
                    mask_mode=args.mask_mode,
                    max_examples=cfg.get("eval_examples", 500),
                )
            model.train()
            peak_mem = (
                torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
            )
            print(f"  [eval] step {step + 1} | val_acc={val_acc:.4f} | peak_mem={peak_mem:.2f}GB")
            history.append({"step": step + 1, "val_acc": val_acc, "peak_mem_gb": peak_mem})

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(
                    {
                        "projector": model.projector.state_dict(),
                        "decoder": model.decoder.state_dict(),
                        "vit": model.vit.state_dict(),
                        "step": step + 1,
                        "val_acc": val_acc,
                        "args": vars(args) | {"config": str(args.config)},
                    },
                    args.output_dir / "best.pt",
                )
        step += 1

    metrics = {
        "injection": args.injection,
        "mask_mode": args.mask_mode,
        "freeze_config": args.freeze_config,
        "best_val_accuracy": best_acc,
        "num_trainable_params": int(num_trainable),
        "peak_memory_gb": (
            torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
        ),
        "history": history,
    }
    with open(args.output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"done | best_val_acc={best_acc:.4f} | trainable={num_trainable:,} | "
        f"metrics -> {args.output_dir / 'metrics.json'}"
    )


if __name__ == "__main__":
    main()
