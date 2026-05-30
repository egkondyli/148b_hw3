"""§5 — Qualitative evaluation of a trained VLM.

Generates predictions on a held-out CLEVR sample and reports per-q_type
accuracy. Useful for both Problem (vlm_qualitative) and Problem (mrope_impl).

Usage:
    uv run python scripts/eval_vlm.py \\
        --checkpoint runs/vlm_all_patches_image_bidir_A/best.pt \\
        --num-examples 10 --save-images

Assumptions about repo helpers (marked `# ASSUMPTION:` inline) — reconcile with
your actual code if they differ:
  * Checkpoints are the dicts written by scripts/train_vlm.py:
      {"projector", "decoder", "vit", "args": {...}, ...}.
  * build_clevr_loaders(tokenizer, img_size, batch_size, injection, image_token)
      -> (train_dl, val_dl); each eval batch is a dict with keys:
        images          (B, 3, H, W) float, ImageNet-normalized
        input_ids       (B, T) the PROMPT only (question, no answer)
        attention_mask  (B, T)
        answers         list[str] gold answers (len B)
        questions       list[str] question text (len B)            [optional]
        q_types         list[str] CLEVR question family (len B)    [optional]
    If questions/q_types are absent we recover questions by decoding input_ids
    and bucket spatial vs. non-spatial from the text.
  * Generation here is causal regardless of the training mask_mode (standard at
    inference time); the trained image-bidir prefix still shapes the learned
    projector/decoder.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from basics.lora import LoRALinear
from basics.vit import ViT
from vlm.model import VisionLanguageModel
from vlm.projector import VisionLanguageProjector

DECODER_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
IMAGE_TOKEN = "<image>"
SPATIAL_WORDS = ("left", "right", "behind", "front")

# ImageNet normalization used by the loaders, for de-normalizing before saving.
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--num-examples", type=int, default=10,
                   help="Number of examples to dump for qualitative inspection")
    p.add_argument("--max-eval", type=int, default=500,
                   help="Number of examples to use for accuracy computation")
    p.add_argument("--max-new-tokens", type=int, default=8,
                   help="CLEVR answers are short; a few tokens suffice")
    p.add_argument("--save-images", action="store_true",
                   help="Save the example images alongside the JSON output")
    p.add_argument("--output-dir", type=Path, default=Path("runs/vlm_qualitative"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Model reconstruction
# --------------------------------------------------------------------------- #
def wrap_decoder_lora(decoder: torch.nn.Module, rank: int, alpha: float) -> None:
    """Re-apply the §5.6 decoder-LoRA wrapping so the checkpoint's LoRA params
    have a matching module structure to load into."""
    for module in decoder.modules():
        for attr in ("q_proj", "v_proj"):
            child = getattr(module, attr, None)
            if isinstance(child, torch.nn.Linear):
                setattr(module, attr, LoRALinear(child, rank, alpha))


def reconstruct_model(checkpoint: Path, device: str):
    ckpt = torch.load(checkpoint, map_location="cpu")
    saved = ckpt.get("args", {}) or {}
    injection = saved.get("injection", "all_patches")
    mask_mode = saved.get("mask_mode", "causal")
    freeze_config = saved.get("freeze_config", "A")

    cfg: dict = {}
    cfg_path = saved.get("config")
    if cfg_path and Path(cfg_path).exists():
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f) or {}

    # Decoder + tokenizer.
    decoder = AutoModelForCausalLM.from_pretrained(
        DECODER_NAME,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    tokenizer = AutoTokenizer.from_pretrained(DECODER_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    image_token_id = None
    if injection == "interleaved":
        tokenizer.add_special_tokens({"additional_special_tokens": [IMAGE_TOKEN]})
        decoder.resize_token_embeddings(len(tokenizer))
        image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)

    if freeze_config == "B":
        wrap_decoder_lora(
            decoder,
            rank=cfg.get("lora_rank", 8),
            alpha=cfg.get("lora_alpha", 16.0),
        )
    decoder.load_state_dict(ckpt["decoder"])

    # ViT.
    vit = ViT(
        img_size=cfg.get("img_size", 64),
        patch_size=cfg.get("patch_size", 8),
        d_model=cfg.get("d_model", 384),
        num_heads=cfg.get("num_heads", 6),
        num_blocks=cfg.get("num_blocks", 6),
        dropout=cfg.get("dropout", 0.1),
    )
    vit.load_state_dict(ckpt["vit"])

    # Projector.
    projector = VisionLanguageProjector(
        d_image=cfg.get("d_model", 384),
        d_decoder=decoder.config.hidden_size,
        expansion=cfg.get("projector_expansion", 4),
    )
    projector.load_state_dict(ckpt["projector"])

    model = VisionLanguageModel(
        vit=vit,
        decoder=decoder,
        tokenizer=tokenizer,
        projector=projector,
        image_token_id=image_token_id,
    ).to(device)
    model.eval()
    return model, tokenizer, injection, mask_mode, cfg, image_token_id


# --------------------------------------------------------------------------- #
# Generation (replicates the prefix injection from VisionLanguageModel.forward)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def generate_batch(
    model: VisionLanguageModel,
    images: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    injection: str,
    image_token_id: int | None,
    max_new_tokens: int,
) -> list[str]:
    device = images.device
    B = images.shape[0]

    if injection == "cls":
        feats = model.vit(images)
    else:
        feats = model.vit(images, return_all_tokens=True)
    visual = model.projector(feats)  # (B, N_vis, d_decoder)
    N_vis = visual.shape[1]

    embed = model.decoder.get_input_embeddings()
    text_embeds = embed(input_ids)  # (B, T, d_decoder)
    visual = visual.to(text_embeds.dtype)
    amask_dtype = attention_mask.dtype

    if injection in ("cls", "all_patches"):
        inputs_embeds = torch.cat([visual, text_embeds], dim=1)
        vis_mask = torch.ones(B, N_vis, device=device, dtype=amask_dtype)
        gen_mask = torch.cat([vis_mask, attention_mask], dim=1)
    else:  # interleaved — replace the <image> placeholder per example
        embeds_list, mask_list = [], []
        for b in range(B):
            pos = (input_ids[b] == image_token_id).nonzero(as_tuple=True)[0][0]
            before, after = text_embeds[b, :pos], text_embeds[b, pos + 1:]
            embeds_list.append(torch.cat([before, visual[b], after], dim=0))
            bm, am = attention_mask[b, :pos], attention_mask[b, pos + 1:]
            vis_mask = torch.ones(N_vis, device=device, dtype=amask_dtype)
            mask_list.append(torch.cat([bm, vis_mask, am], dim=0))
        inputs_embeds = torch.stack(embeds_list)
        gen_mask = torch.stack(mask_list)

    generated = model.decoder.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=gen_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=model.tokenizer.pad_token_id,
    )
    # With inputs_embeds (no input_ids), generate returns only the continuation.
    return model.tokenizer.batch_decode(generated, skip_special_tokens=True)


# --------------------------------------------------------------------------- #
# Answer matching
# --------------------------------------------------------------------------- #
def _normalize(ans: str) -> str:
    ans = ans.strip().lower()
    ans = re.sub(r"[^a-z0-9 ]", "", ans)
    return ans.split()[0] if ans.split() else ans


def exact_match(pred: str, gold: str) -> bool:
    """Prefer the repo's clevr_exact_match; fall back to first-token compare."""
    try:
        from vlm.eval import clevr_exact_match  # noqa: WPS433

        return bool(clevr_exact_match(pred, gold))
    except Exception:
        return _normalize(pred) == _normalize(gold)


def is_spatial(question: str) -> bool:
    q = question.lower()
    return any(w in q for w in SPATIAL_WORDS)


# --------------------------------------------------------------------------- #
# Image saving
# --------------------------------------------------------------------------- #
def save_image(tensor: torch.Tensor, path: Path) -> bool:
    try:
        from PIL import Image  # noqa: WPS433

        img = tensor.detach().cpu().float()
        img = img * _IMAGENET_STD + _IMAGENET_MEAN  # de-normalize
        img = img.clamp(0, 1).mul(255).round().byte()
        img = img.permute(1, 2, 0).numpy()  # (H, W, 3)
        Image.fromarray(img).save(path)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  (could not save image {path.name}: {exc})")
        return False


# --------------------------------------------------------------------------- #
def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    # 1. Reconstruct the VLM.
    model, tokenizer, injection, mask_mode, cfg, image_token_id = reconstruct_model(
        args.checkpoint, device
    )
    print(
        f"loaded checkpoint | injection={injection} | mask_mode={mask_mode} "
        f"| split={args.split}"
    )

    # 2. Eval loader. ASSUMPTION: see header.
    from vlm.data import build_clevr_loaders

    loaders = build_clevr_loaders(
        tokenizer=tokenizer,
        img_size=cfg.get("img_size", 64),
        batch_size=cfg.get("batch_size", 32),
        injection=injection,
        image_token=IMAGE_TOKEN,
    )
    train_dl, val_dl = loaders[0], loaders[1]
    eval_dl = val_dl  # 'test' falls back to val unless your loader exposes it

    # 3. Generate over up to --max-eval examples; bucket by q_type + spatiality.
    img_dir = args.output_dir / "images"
    if args.save_images:
        img_dir.mkdir(parents=True, exist_ok=True)

    examples_path = args.output_dir / "examples.jsonl"
    examples_file = examples_path.open("w")

    total = correct = 0
    per_type: dict[str, list[int]] = {}        # q_type -> [correct, total]
    spatial = [0, 0]                            # [correct, total]
    non_spatial = [0, 0]
    dumped = 0

    for batch in eval_dl:
        if total >= args.max_eval:
            break
        images = batch["images"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        B = images.shape[0]

        golds = batch.get("answers")
        questions = batch.get("questions")
        q_types = batch.get("q_types")
        if questions is None:
            questions = tokenizer.batch_decode(input_ids, skip_special_tokens=True)
        if golds is None:
            raise KeyError(
                "Eval batch must provide gold 'answers'. Adjust build_clevr_loaders "
                "to include them (see header assumptions)."
            )

        preds = generate_batch(
            model, images, input_ids, attention_mask,
            injection, image_token_id, args.max_new_tokens,
        )

        for b in range(B):
            if total >= args.max_eval:
                break
            pred = preds[b].strip()
            gold = str(golds[b]).strip()
            question = str(questions[b]).strip()
            ok = exact_match(pred, gold)

            total += 1
            correct += int(ok)

            qt = str(q_types[b]) if q_types is not None else (
                "spatial" if is_spatial(question) else "other"
            )
            per_type.setdefault(qt, [0, 0])
            per_type[qt][0] += int(ok)
            per_type[qt][1] += 1

            bucket = spatial if is_spatial(question) else non_spatial
            bucket[0] += int(ok)
            bucket[1] += 1

            # 4. Qualitative dump for the first --num-examples.
            if dumped < args.num_examples:
                image_file = None
                if args.save_images:
                    image_file = f"images/example_{dumped:02d}.png"
                    save_image(images[b], args.output_dir / image_file)
                record = {
                    "image_file": image_file,
                    "question": question,
                    "gold": gold,
                    "prediction": pred,
                    "correct": ok,
                    "q_type": qt,
                }
                examples_file.write(json.dumps(record) + "\n")
                dumped += 1

    examples_file.close()

    # 5. Summary.
    overall = correct / max(total, 1)
    summary = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "injection": injection,
        "mask_mode": mask_mode,
        "num_evaluated": total,
        "overall_accuracy": overall,
        "per_q_type_accuracy": {
            k: {"accuracy": c / max(n, 1), "n": n} for k, (c, n) in sorted(per_type.items())
        },
        "spatial_accuracy": {
            "accuracy": spatial[0] / max(spatial[1], 1),
            "n": spatial[1],
        },
        "non_spatial_accuracy": {
            "accuracy": non_spatial[0] / max(non_spatial[1], 1),
            "n": non_spatial[1],
        },
    }
    with open(args.output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nEvaluated {total} examples | overall exact-match = {overall:.4f}")
    print(f"{'q_type':<24}{'acc':>8}{'n':>8}")
    print("-" * 40)
    for qt, (c, n) in sorted(per_type.items()):
        print(f"{qt:<24}{c / max(n, 1):>8.4f}{n:>8d}")
    print("-" * 40)
    print(f"{'spatial':<24}{spatial[0] / max(spatial[1], 1):>8.4f}{spatial[1]:>8d}")
    print(f"{'non-spatial':<24}{non_spatial[0] / max(non_spatial[1], 1):>8.4f}{non_spatial[1]:>8d}")
    print(f"\nwrote {dumped} examples -> {examples_path}")
    print(f"summary -> {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
