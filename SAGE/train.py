import argparse
import json
import logging
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm

from dataset import AIGIImageDataset, ValidationImageDataset
from models import DecomposeModel
from utils import FULL_CHECKPOINT_MODE, LEGACY_BATCH_SIZE_KEY, LIGHTWEIGHT_CHECKPOINT_MODE
from utils.augmentation import ForensicAugmentation
from utils.losses import SoftTripleCombinedLoss
from utils.metrics import compute_metrics


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logging(log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "train.log"

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def get_lr_scheduler(optimizer, warmup_epochs: int, total_epochs: int, steps_per_epoch: int):
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def collate_training_batch(batch):
    images = torch.stack([b["image"] for b in batch])
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    n_captions = [b["n_captions"] for b in batch]

    all_tokens = []
    for b in batch:
        tokens = b["text_tokens"]
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)
        all_tokens.append(tokens)

    flat_tokens = torch.cat(all_tokens, dim=0)

    return {
        "images": images,
        "text_tokens": flat_tokens,
        "labels": labels,
        "n_captions": n_captions,
    }


def collate_validation_batch(batch):
    images = torch.stack([b["image"] for b in batch])
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    return {"images": images, "labels": labels}


def compute_2class_probs(logits: torch.Tensor) -> np.ndarray:
    probs = F.softmax(logits, dim=-1)[:, 1]
    return probs.detach().cpu().numpy()


def train_one_epoch(model, dataloader, criterion, optimizer, scheduler, device, epoch=0, total_epochs=0):
    model.train()
    total_loss = 0.0
    total_ce_paired, total_ce_proxy = 0.0, 0.0
    total_img_consist, total_delta_consist = 0.0, 0.0
    total_hsic = 0.0
    all_labels, all_probs = [], []
    step = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{total_epochs} [Train]",
                leave=True, dynamic_ncols=True)
    for batch in pbar:
        labels = batch["labels"].to(device)
        outputs = model(
            batch["images"].to(device),
            text_tokens=batch["text_tokens"].to(device),
            n_captions=batch["n_captions"],
            labels=labels,
        )

        loss_dict = criterion(
            outputs["logits_paired"], outputs["logits_proxy"],
            outputs["z_paired"], outputs["z_proxy"],
            labels,
            text_feat=outputs["text_feat"],
        )

        optimizer.zero_grad()
        loss_dict["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss_dict["loss"].item()
        total_ce_paired += loss_dict["ce_paired"]
        total_ce_proxy += loss_dict["ce_proxy"]
        total_img_consist += loss_dict["img_consist"]
        total_delta_consist += loss_dict["delta_consist"]
        total_hsic += loss_dict["hsic"]

        probs = compute_2class_probs(outputs["logits_proxy"])
        all_probs.extend(probs)
        all_labels.extend(labels.cpu().numpy())

        step += 1
        pbar.set_postfix(
            loss=f"{total_loss/step:.4f}",
            ce_p=f"{total_ce_paired/step:.4f}",
            ce_x=f"{total_ce_proxy/step:.4f}",
            hsic=f"{total_hsic/step:.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
        )

    metrics = compute_metrics(np.array(all_labels), np.array(all_probs))
    avg_losses = {
        "total": total_loss / step,
        "ce_paired": total_ce_paired / step,
        "ce_proxy": total_ce_proxy / step,
        "img_consist": total_img_consist / step,
        "delta_consist": total_delta_consist / step,
        "hsic": total_hsic / step,
    }
    return avg_losses, metrics


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    all_labels, all_probs = [], []
    total_loss = 0.0
    ce_loss_fn = nn.CrossEntropyLoss()
    step = 0

    pbar = tqdm(dataloader, desc="[Val]", leave=True, dynamic_ncols=True)
    for batch in pbar:
        labels = batch["labels"].to(device)
        outputs = model(batch["images"].to(device))
        loss = ce_loss_fn(outputs["logits"], labels)
        total_loss += loss.item()

        probs = compute_2class_probs(outputs["logits"])
        all_probs.extend(probs)
        all_labels.extend(labels.cpu().numpy())
        step += 1
        pbar.set_postfix(loss=f"{total_loss/step:.4f}")

    metrics = compute_metrics(np.array(all_labels), np.array(all_probs))
    avg_loss = total_loss / max(step, 1)
    return {"total": avg_loss}, metrics


def main():
    parser = argparse.ArgumentParser(description="Train SAGE.", allow_abbrev=False)
    default_config = Path(__file__).resolve().parent / "configs" / "default.yaml"
    parser.add_argument("--config", default=str(default_config), metavar="FILE",
                        help="Path to the training YAML configuration.")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    paths = cfg.get("paths", {})
    for name in ("metadata", "real_dir", "fake_dir", "val_real_dir", "val_fake_dir", "output_dir"):
        value = paths.get(name)
        if not isinstance(value, str) or not value.strip() or value.startswith("/path/to/"):
            parser.error(f"Set paths.{name} in {args.config}.")
        path = Path(value).expanduser()
        if name == "metadata" and not path.is_file():
            parser.error(f"Training metadata file does not exist: {path}")
        if name not in {"metadata", "output_dir"} and not path.is_dir():
            parser.error(f"Image directory does not exist: {path}")
        paths[name] = str(path)

    output_dir = Path(paths["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    run_prefix = time.strftime("softtriple_%Y%m%d_%H%M%S_")
    run_dir = Path(tempfile.mkdtemp(prefix=run_prefix, dir=output_dir))

    logger = setup_logging(run_dir)

    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    logger.info(f"Run name: {run_dir.name}")
    logger.info(f"Run directory: {run_dir}")
    logger.info(f"Variant: SoftTriple K={cfg['model'].get('K', 2)}")
    logger.info(f"  bottleneck_dim={cfg['model'].get('bottleneck_dim', 256)}, "
                f"mlp={cfg['model']['mlp_hidden_dims']}, dropout={cfg['model']['dropout']}")
    logger.info(f"  lr={cfg['training']['lr']}, wd={cfg['training']['weight_decay']}, "
                f"epochs={cfg['training']['epochs']}, warmup={cfg['training']['warmup_epochs']}")
    logger.info(f"  softtriple: scale={cfg['model'].get('softtriple_scale', 20.0)}, "
                f"margin={cfg['model'].get('softtriple_margin', 0.1)}, "
                f"gamma={cfg['model'].get('softtriple_gamma', 0.1)}")
    logger.info(f"  consistency: img={cfg['training'].get('img_consistency_scale', 1.0)}, "
                f"delta={cfg['training'].get('delta_consistency_scale', 0.5)}, "
                f"hsic={cfg['training'].get('hsic_scale', 0.0)} "
                f"[kernel={cfg['training'].get('hsic_kernel', 'linear')}]")
    logger.info("  text_proxy init: random")

    set_seed(cfg["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    logger.info("=== Building DecomposeModel (SoftTriple) ===")
    model = DecomposeModel(
        clip_model_name=cfg["clip"]["model_name"],
        clip_pretrained=cfg["clip"]["pretrained"],
        feature_dim=cfg["clip"]["feature_dim"],
        bottleneck_dim=cfg["model"].get("bottleneck_dim", 256),
        mlp_hidden_dims=cfg["model"]["mlp_hidden_dims"],
        dropout=cfg["model"]["dropout"],
        K=cfg["model"].get("K", 2),
        softtriple_scale=cfg["model"].get("softtriple_scale", 20.0),
        softtriple_margin=cfg["model"].get("softtriple_margin", 0.1),
        softtriple_gamma=cfg["model"].get("softtriple_gamma", 0.1),
        real_prompts=cfg["prompts"]["real"],
        fake_prompts=cfg["prompts"]["fake"],
    ).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  Trainable: {trainable_params:,} / Total: {total_params:,}")

    aug_cfg = cfg.get("augmentation", {})
    if aug_cfg:
        train_aug = ForensicAugmentation(
            blur_prob=aug_cfg.get("blur_prob", 0.5),
            blur_sig=tuple(aug_cfg.get("blur_sig", [0.0, 3.0])),
            jpeg_prob=aug_cfg.get("jpeg_prob", 0.5),
            jpeg_qual=tuple(aug_cfg.get("jpeg_qual", [30, 100])),
            jpeg_method=aug_cfg.get("jpeg_method", "pil,cv2"),
            webp_prob=aug_cfg.get("webp_prob", 0.0),
            webp_qual=tuple(aug_cfg.get("webp_qual", [30, 100])),
            resize_prob=aug_cfg.get("resize_prob", 0.2),
            resize_size=aug_cfg.get("resize_size", 256),
            resize_ratio=aug_cfg.get("resize_ratio", 0.75),
            jitter_prob=aug_cfg.get("jitter_prob", 0.8),
            grayscale_prob=aug_cfg.get("grayscale_prob", 0.2),
            cutout_prob=aug_cfg.get("cutout_prob", 0.2),
            noise_prob=aug_cfg.get("noise_prob", 0.2),
            rot90_prob=aug_cfg.get("rot90_prob", 1.0),
            flip_prob=aug_cfg.get("flip_prob", 0.5),
        )
        logger.info(f"  Augmentation: {train_aug}")
    else:
        train_aug = None
        logger.info("  Augmentation: disabled")

    logger.info("=== Loading datasets ===")
    train_dataset = AIGIImageDataset(
        metadata_path=paths["metadata"],
        real_dir=paths["real_dir"],
        fake_dir=paths["fake_dir"],
        preprocess=model.preprocess,
        tokenizer=model.tokenizer,
        split="train",
        train_ratio=1.0,
        val_ratio=0.0,
        seed=cfg["training"]["seed"],
        augmentation=train_aug,
    )

    val_dataset = ValidationImageDataset(
        real_dir=paths["val_real_dir"],
        fake_dir=paths["val_fake_dir"],
        preprocess=model.preprocess,
    )
    val_dataset.check_training_overlap(train_dataset.samples)

    bs = cfg["training"].get(LEGACY_BATCH_SIZE_KEY, cfg["training"]["batch_size"])
    logger.info(f"  Batch size: {bs}")

    train_loader = DataLoader(
        train_dataset, batch_size=bs, shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=True, drop_last=True, collate_fn=collate_training_batch,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=bs, shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=True, collate_fn=collate_validation_batch,
    )

    logger.info(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    criterion = SoftTripleCombinedLoss(
        img_consistency_scale=cfg["training"].get("img_consistency_scale", 1.0),
        delta_consistency_scale=cfg["training"].get("delta_consistency_scale", 0.5),
        hsic_scale=cfg["training"].get("hsic_scale", 0.0),
        hsic_kernel=cfg["training"].get("hsic_kernel", "linear"),
    )

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    scheduler = get_lr_scheduler(
        optimizer, cfg["training"]["warmup_epochs"],
        cfg["training"]["epochs"], len(train_loader),
    )

    val_metric_name = "auc"
    best_score = 0.0
    history = []
    logger.info(f"  Best-checkpoint criterion: val {val_metric_name}")

    logger.info("\n=== Training (SoftTriple + Consistency) ===")
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        t0 = time.time()
        train_losses, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            device, epoch=epoch, total_epochs=cfg["training"]["epochs"],
        )
        val_losses, val_metrics = evaluate(model, val_loader, device)
        elapsed = time.time() - t0

        logger.info(f"\nEpoch {epoch}/{cfg['training']['epochs']} ({elapsed:.1f}s)")
        logger.info(
            f"  Train loss: {train_losses['total']:.4f} "
            f"(ce_p={train_losses['ce_paired']:.4f}, ce_x={train_losses['ce_proxy']:.4f}, "
            f"img={train_losses['img_consist']:.4f}, delta={train_losses['delta_consist']:.4f}, "
            f"hsic={train_losses['hsic']:.4f})"
        )
        logger.info(f"  Train  Acc: {train_metrics['accuracy']:.4f} | "
                     f"R-Acc: {train_metrics['real_accuracy']:.4f} | F-Acc: {train_metrics['fake_accuracy']:.4f} | "
                     f"BalAcc: {train_metrics['balanced_accuracy']:.4f} | "
                     f"AUC: {train_metrics['auc']:.4f} | AP: {train_metrics['ap']:.4f}")
        logger.info(f"  Val   loss: {val_losses['total']:.4f}")
        logger.info(f"  Val    Acc: {val_metrics['accuracy']:.4f} | "
                     f"R-Acc: {val_metrics['real_accuracy']:.4f} | F-Acc: {val_metrics['fake_accuracy']:.4f} | "
                     f"BalAcc: {val_metrics['balanced_accuracy']:.4f} | "
                     f"AUC: {val_metrics['auc']:.4f} | AP: {val_metrics['ap']:.4f}")

        proxy_norm = model.text_proxy.norm().item()
        logger.info(f"  proxy_norm: {proxy_norm:.4f}")

        epoch_record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train": {**train_losses, **train_metrics},
            "val": {**val_losses, **val_metrics},
            "proxy_norm": proxy_norm,
        }
        history.append(epoch_record)

        current_score = val_metrics[val_metric_name]
        if current_score > best_score:
            best_score = current_score
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "val_metric_name": val_metric_name,
                "config": cfg,
                "mode": FULL_CHECKPOINT_MODE,
            }, run_dir / f"best_model_ep{epoch}.pt")
            trainable_state = {
                k: v for k, v in model.state_dict().items()
                if "clip_model" not in k
            }
            torch.save({
                "epoch": epoch,
                "model_state_dict": trainable_state,
                "val_metrics": val_metrics,
                "val_metric_name": val_metric_name,
                "config": cfg,
                "mode": LIGHTWEIGHT_CHECKPOINT_MODE,
            }, run_dir / f"best_model_light_ep{epoch}.pt")
            logger.info(f"  ** New best {val_metric_name}: {best_score:.4f} (saved)")

    torch.save({
        "epoch": cfg["training"]["epochs"],
        "model_state_dict": model.state_dict(),
        "config": cfg,
        "mode": FULL_CHECKPOINT_MODE,
    }, run_dir / "final_model.pt")

    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"\n=== Training complete ===")
    logger.info(f"  Best {val_metric_name}: {best_score:.4f}")
    logger.info(f"  All outputs saved to: {run_dir}")


if __name__ == "__main__":
    main()
