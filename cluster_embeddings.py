"""
Extract BTTR encoder embeddings from YOLO character crops and cluster them.

Run from the project root:
    python cluster_embeddings.py --n_clusters 20 --data_dir demo_data

Outputs by default:
    cluster_results.npz
    cluster_metadata.csv
    cluster_viz.png
    cluster_samples/cluster_XX_nYYY.png
"""

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from torchvision import transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_NOM_IDS_SRC = PROJECT_ROOT / "nom-ids" / "nom-ids-ocr" / "src"
if LOCAL_NOM_IDS_SRC.exists() and str(LOCAL_NOM_IDS_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_NOM_IDS_SRC))

from nom_ids_ocr.data import SeqVocab
from nom_ids_ocr.lit_trainer import LitBTTR

from config import Config


@dataclass
class SampleMeta:
    image_file: str
    bbox_idx: int
    class_id: str
    bbox_norm: Tuple[float, float, float, float]
    crop_xyxy: Tuple[int, int, int, int]


def load_vocab() -> SeqVocab:
    with open(Config.VOCAB_IDS, "r", encoding="utf-8") as f:
        base_vocab = f.read().split("\n")

    ids_dict = {}
    with open(Config.IDS_EXP, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                ids_dict[parts[0]] = parts[1]

    return SeqVocab(base_vocab, ids_dict)


def load_model(checkpoint_path: Path, vocab_size: int, device: str) -> LitBTTR:
    model = LitBTTR.load_from_checkpoint(
        checkpoint_path=str(checkpoint_path),
        map_location=device,
        d_model=256,
        growth_rate=24,
        num_layers=16,
        nhead=8,
        num_decoder_layers=3,
        dim_feedforward=1024,
        dropout=0.3,
        beam_size=Config.OCR_BEAM_SIZE,
        max_len=Config.OCR_MAX_LEN,
        alpha=Config.OCR_ALPHA,
        learning_rate=1.0,
        patience=20,
        vocab_size=vocab_size,
        SOS_IDX=1,
        EOS_IDX=2,
        PAD_IDX=0,
    )
    model.eval()
    model.to(device)
    return model


def get_bttr_encoder(model: LitBTTR):
    """Return the real BTTR image encoder from LitBTTR."""
    candidates = [
        model,
        getattr(model, "model", None),
        getattr(model, "module", None),
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        bttr = getattr(candidate, "bttr", None)
        encoder = getattr(bttr, "encoder", None) if bttr is not None else None
        if encoder is not None:
            return encoder

    raise AttributeError(
        "Could not find the BTTR encoder. Expected a LitBTTR model with model.bttr.encoder."
    )


def create_transform():
    return transforms.Compose(
        [
            transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
            transforms.RandomInvert(p=1.0),
            transforms.ToTensor(),
        ]
    )


def find_image_for_label(txt_file: Path) -> Path | None:
    for suffix in (".jpg", ".jpeg", ".png"):
        img_file = txt_file.with_suffix(suffix)
        if img_file.exists():
            return img_file
    return None


def read_yolo_labels(txt_file: Path) -> Iterable[Tuple[str, Tuple[float, float, float, float]]]:
    with open(txt_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            class_id = parts[0]
            try:
                bbox = tuple(float(v) for v in parts[1:5])
            except ValueError:
                continue
            yield class_id, bbox


def crop_from_yolo_bbox(
    image: Image.Image,
    bbox_norm: Sequence[float],
    expand_ratio: float,
) -> Tuple[Image.Image, Tuple[int, int, int, int]] | None:
    width, height = image.size
    cx, cy, bw, bh = bbox_norm

    cx *= width
    cy *= height
    bw *= width
    bh *= height

    side = max(bw, bh) * expand_ratio
    x1 = max(0, int(cx - side / 2))
    y1 = max(0, int(cy - side / 2))
    x2 = min(width, int(cx + side / 2))
    y2 = min(height, int(cy + side / 2))

    if x2 <= x1 or y2 <= y1:
        return None

    return image.crop((x1, y1, x2, y2)), (x1, y1, x2, y2)


def encode_batch(
    model: LitBTTR,
    batch_tensors: Sequence[torch.Tensor],
    device: str,
) -> np.ndarray:
    """Encode a batch of crops using model.bttr.encoder(img, img_mask)."""
    if not batch_tensors:
        return np.empty((0, 0), dtype=np.float32)

    encoder = get_bttr_encoder(model)
    imgs = torch.stack(list(batch_tensors), dim=0).to(device)

    # This mirrors LitBTTR.beam_search: mask is [B, H, W] and all zeros for real pixels.
    img_mask = torch.zeros(
        (imgs.size(0), imgs.size(2), imgs.size(3)),
        dtype=torch.long,
        device=device,
    )

    with torch.no_grad():
        features, _feature_mask = encoder(imgs, img_mask)

    if features.dim() == 3:
        vectors = features.amax(dim=1)
    elif features.dim() == 4:
        vectors = features.amax(dim=(-2, -1))
    elif features.dim() == 2:
        vectors = features
    else:
        vectors = features.flatten(start_dim=1)

    return vectors.detach().cpu().numpy().astype(np.float32)


def collect_embeddings(
    data_dir: Path,
    model: LitBTTR,
    device: str,
    batch_size: int,
    expand_ratio: float,
) -> Tuple[np.ndarray, List[SampleMeta], List[Image.Image]]:
    transform = create_transform()
    embeddings: List[np.ndarray] = []
    metadata: List[SampleMeta] = []
    crops: List[Image.Image] = []

    pending_tensors: List[torch.Tensor] = []
    pending_meta: List[SampleMeta] = []
    pending_crops: List[Image.Image] = []

    def flush_pending() -> None:
        if not pending_tensors:
            return
        batch_embeddings = encode_batch(model, pending_tensors, device)
        embeddings.extend(batch_embeddings)
        metadata.extend(pending_meta)
        crops.extend(pending_crops)
        pending_tensors.clear()
        pending_meta.clear()
        pending_crops.clear()

    txt_files = sorted(data_dir.rglob("*.txt"))
    if not txt_files:
        print(f"No label files found under {data_dir}")

    for txt_file in txt_files:
        img_file = find_image_for_label(txt_file)
        if img_file is None:
            print(f"Skipping {txt_file}: matching image not found")
            continue

        image = Image.open(img_file).convert("RGB")
        labels = list(read_yolo_labels(txt_file))
        print(f"{img_file.name}: {len(labels)} boxes")

        for bbox_idx, (class_id, bbox_norm) in enumerate(labels):
            crop_result = crop_from_yolo_bbox(image, bbox_norm, expand_ratio)
            if crop_result is None:
                print(f"  invalid crop at bbox {bbox_idx}, skipping")
                continue

            crop, crop_xyxy = crop_result
            pending_tensors.append(transform(crop))
            pending_crops.append(crop.copy())
            pending_meta.append(
                SampleMeta(
                    image_file=str(img_file),
                    bbox_idx=bbox_idx,
                    class_id=class_id,
                    bbox_norm=tuple(float(v) for v in bbox_norm),
                    crop_xyxy=crop_xyxy,
                )
            )

            if len(pending_tensors) >= batch_size:
                flush_pending()

    flush_pending()

    if not embeddings:
        return np.empty((0,), dtype=np.float32), metadata, crops

    return np.vstack(embeddings), metadata, crops


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(embeddings, axis=1, keepdims=True)
    denom = np.maximum(denom, 1e-12)
    return embeddings / denom


def run_clustering(
    embeddings: np.ndarray,
    n_clusters: int,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if n_clusters > len(embeddings):
        raise ValueError(
            f"n_clusters={n_clusters} is larger than sample count={len(embeddings)}"
        )

    print(f"KMeans: k={n_clusters}, samples={len(embeddings)}, dim={embeddings.shape[1]}")
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(embeddings)

    counts = np.bincount(labels, minlength=n_clusters)
    for cluster_id, count in enumerate(counts):
        print(f"  cluster {cluster_id:02d}: {count} samples")

    return labels, km.cluster_centers_


def save_metadata_csv(path: Path, metadata: Sequence[SampleMeta], labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "cluster",
                "image_file",
                "bbox_idx",
                "class_id",
                "bbox_cx",
                "bbox_cy",
                "bbox_w",
                "bbox_h",
                "crop_x1",
                "crop_y1",
                "crop_x2",
                "crop_y2",
            ]
        )
        for label, meta in zip(labels, metadata):
            writer.writerow(
                [
                    int(label),
                    meta.image_file,
                    meta.bbox_idx,
                    meta.class_id,
                    *meta.bbox_norm,
                    *meta.crop_xyxy,
                ]
            )


def visualize_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
    output_path: Path,
    random_state: int,
) -> None:
    if len(embeddings) < 5:
        print("Skipping t-SNE: need at least 5 samples")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    perplexity = min(30, len(embeddings) - 1)
    coords = TSNE(
        n_components=2,
        random_state=random_state,
        perplexity=perplexity,
        init="pca",
        learning_rate=200.0,
    ).fit_transform(embeddings)

    cmap = plt.get_cmap("tab20", n_clusters)
    fig, ax = plt.subplots(figsize=(12, 9))
    for cluster_id in range(n_clusters):
        mask = labels == cluster_id
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            color=cmap(cluster_id),
            s=24,
            alpha=0.75,
            label=f"C{cluster_id:02d}",
        )

    ax.legend(loc="best", fontsize=7, ncol=4, markerscale=1.5)
    ax.set_title(f"BTTR encoder embeddings ({n_clusters} clusters)")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")


def save_cluster_grids(
    crops: Sequence[Image.Image],
    embeddings: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    output_dir: Path,
    n_clusters: int,
    max_per_cluster: int,
    thumb_size: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for cluster_id in range(n_clusters):
        indices = np.where(labels == cluster_id)[0]
        if len(indices) == 0:
            continue

        distances = np.linalg.norm(embeddings[indices] - centers[cluster_id], axis=1)
        indices = indices[np.argsort(distances)[:max_per_cluster]]

        cols = min(8, len(indices))
        rows = int(math.ceil(len(indices) / cols))
        pad = 8
        title_h = 30
        canvas_w = cols * thumb_size + (cols + 1) * pad
        canvas_h = title_h + rows * thumb_size + (rows + 1) * pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((pad, 8), f"Cluster {cluster_id:02d}  n={np.sum(labels == cluster_id)}", fill="black")

        for tile_idx, sample_idx in enumerate(indices):
            row = tile_idx // cols
            col = tile_idx % cols
            x = pad + col * (thumb_size + pad)
            y = title_h + pad + row * (thumb_size + pad)

            thumb = ImageOps.pad(
                crops[int(sample_idx)].convert("RGB"),
                (thumb_size, thumb_size),
                color="white",
                centering=(0.5, 0.5),
            )
            canvas.paste(thumb, (x, y))
            draw.rectangle(
                (x, y, x + thumb_size - 1, y + thumb_size - 1),
                outline=(210, 210, 210),
                width=1,
            )

        out_path = output_dir / f"cluster_{cluster_id:02d}_n{np.sum(labels == cluster_id):03d}.png"
        canvas.save(out_path)

    print(f"Saved cluster sample grids under {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_clusters", type=int, default=20)
    parser.add_argument("--data_dir", type=Path, default=Path("demo_data"))
    parser.add_argument("--checkpoint", type=Path, default=Config.OCR_CHECKPOINT)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--expand_ratio", type=float, default=Config.BBOX_EXPAND_RATIO)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory for all output files. If set, output_npz/output_csv/output_viz/samples_dir are placed inside it.",
    )
    parser.add_argument("--output_npz", type=Path, default=Path("cluster_results.npz"))
    parser.add_argument("--output_csv", type=Path, default=Path("cluster_metadata.csv"))
    parser.add_argument("--output_viz", type=Path, default=Path("cluster_viz.png"))
    parser.add_argument("--samples_dir", type=Path, default=Path("cluster_samples"))
    parser.add_argument("--max_grid_samples", type=int, default=40)
    parser.add_argument("--thumb_size", type=int, default=96)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument(
        "--no_normalize",
        action="store_true",
        help="Disable L2 normalization before KMeans/t-SNE.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        args.output_npz = args.output_dir / args.output_npz.name
        args.output_csv = args.output_dir / args.output_csv.name
        args.output_viz = args.output_dir / args.output_viz.name
        args.samples_dir = args.output_dir / args.samples_dir.name

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    vocab = load_vocab()
    model = load_model(args.checkpoint, vocab_size=len(vocab), device=device)
    print("Using feature source: model.bttr.encoder(img, img_mask)")

    embeddings_raw, metadata, crops = collect_embeddings(
        data_dir=args.data_dir,
        model=model,
        device=device,
        batch_size=args.batch_size,
        expand_ratio=args.expand_ratio,
    )

    print(f"Total embeddings: {len(embeddings_raw)}, shape={embeddings_raw.shape}")
    if len(embeddings_raw) == 0:
        print("No embeddings were extracted. Check --data_dir and label/image file pairs.")
        return

    embeddings_for_cluster = embeddings_raw if args.no_normalize else l2_normalize(embeddings_raw)
    labels, centers = run_clustering(
        embeddings_for_cluster,
        n_clusters=args.n_clusters,
        random_state=args.random_state,
    )

    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output_npz,
        embeddings=embeddings_raw,
        embeddings_cluster_space=embeddings_for_cluster,
        labels=labels,
        centers=centers,
    )
    save_metadata_csv(args.output_csv, metadata, labels)
    visualize_tsne(
        embeddings_for_cluster,
        labels,
        args.n_clusters,
        args.output_viz,
        args.random_state,
    )
    save_cluster_grids(
        crops,
        embeddings_for_cluster,
        labels,
        centers,
        args.samples_dir,
        args.n_clusters,
        args.max_grid_samples,
        args.thumb_size,
    )

    print(f"Saved {args.output_npz}")
    print(f"Saved {args.output_csv}")


if __name__ == "__main__":
    main()
