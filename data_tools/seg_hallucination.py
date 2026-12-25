"""
Segmentation-based hallucination metrics of SR outputs against the GT: does the SR image have the regions of the GT,
and only those, with the same content?

The same segmenter runs on the SR image and on the GT (cached), with the same settings:

sam2 (SAM 2.1 large, automatic masks; class-agnostic structure). The masks of an image are flattened into a partition:
each pixel takes the smallest mask that covers it, pixels covered by no mask are left out. Segments smaller than
--min_area (fraction of the image) are ignored. A GT segment is found in the SR image if an SR segment overlaps it
with IoU >= --iou (and vice versa); with IoU > 0.5 the match is unique, as the segments of a partition are disjoint.
  seg_recall      fraction of the GT segments found in the SR image (low = structures lost)
  seg_precision   fraction of the SR segments found in the GT (low = structures invented)
  seg_f           their F-score
  lost_area       fraction of the image covered by GT segments not found in the SR image
  invented_area   fraction of the image covered by SR segments with no GT counterpart: area of invented structure
  covering        segmentation covering of the GT: mean over the GT segments of the best IoU, weighted by area
  NB: SegESR is trained with SAM 2 (its masks of the LR as input, its features in the loss). The generator here has
  denser points and the default thresholds, but it is the same model: see m2f for an independent segmenter.

m2f (Mask2Former Swin-L, ADE20K semantic, 150 classes; independent of SAM 2; content of the regions).
  sem_acc         fraction of the pixels with the same class in the SR image and in the GT (1 - class flips)
  sem_miou        mean over the classes of either image of the IoU of their regions in SR and GT (a class only in
                  the SR image, i.e. invented content, has IoU 0)

Per-image values are averaged over the images (NaN, e.g. no GT segment above min_area, are skipped).
Results go to <output_dir>/<dataset>/seghall_<name>.json, in the format of data_tools/metrics.py
(python3 data_tools/results_table.py --prefix seghall), the per-image values to perimage_seghall_<name>.json.
The GT label maps are cached in --cache_dir/<dataset>/<segmenter>/<stem>.npz.

Usage (one-step environment, GPU):
    python data_tools/seg_hallucination.py --dataset RealSR --names freqortho freqortho_sam_full
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# Make `segesr` and the vendored packages importable without installation
PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _path in (PROJECT_ROOT, PROJECT_ROOT / "third_party"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

M2F_REPO = "facebook/mask2former-swin-large-ade-semantic"

def masks_to_partition(masks, shape):
    """Label map (int32, 0 = no mask) of boolean masks: each pixel takes the smallest mask that covers it."""

    labels = np.zeros(shape, np.int32)
    for label, mask in enumerate(sorted(masks, key=lambda m: int(m.sum()), reverse=True), 1):
        labels[mask] = label
    return labels

def overlap(a, b):
    """Contingency table of two label maps of the same shape: counts[i, j] = pixels with label i in a and j in b."""

    if a.shape != b.shape:
        raise ValueError(f"Label maps of different shapes: {a.shape}, {b.shape}")
    nb = int(b.max()) + 1
    flat = a.ravel().astype(np.int64) * nb + b.ravel()
    return np.bincount(flat, minlength=(int(a.max()) + 1) * nb).reshape(-1, nb)

def partition_metrics(gt, sr, iou_threshold=0.5, min_area=0.0005):
    """Segment-level agreement of the SR partition with the GT partition (label 0 = unsegmented, ignored)."""

    counts = overlap(gt, sr).astype(np.float64)
    gt_area, sr_area = counts.sum(1)[1:], counts.sum(0)[1:]
    inter = counts[1:, 1:]
    union = gt_area[:, None] + sr_area[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

    gt_keep, sr_keep = gt_area >= min_area * gt.size, sr_area >= min_area * gt.size
    iou, gt_area, sr_area = iou[gt_keep][:, sr_keep], gt_area[gt_keep], sr_area[sr_keep]
    best_gt = iou.max(1) if iou.shape[1] else np.zeros(len(gt_area))
    best_sr = iou.max(0) if iou.shape[0] else np.zeros(len(sr_area))
    found_gt, found_sr = best_gt >= iou_threshold, best_sr >= iou_threshold

    recall = found_gt.mean() if len(gt_area) else np.nan
    precision = found_sr.mean() if len(sr_area) else np.nan
    f_score = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {
        "seg_recall": float(recall),
        "seg_precision": float(precision),
        "seg_f": float(f_score),
        "lost_area": float(gt_area[~found_gt].sum() / gt.size),
        "invented_area": float(sr_area[~found_sr].sum() / gt.size),
        "covering": float((gt_area * best_gt).sum() / gt_area.sum()) if gt_area.sum() else np.nan,
    }

def semantic_metrics(gt, sr):
    """Class agreement of two semantic label maps."""

    counts = overlap(gt, sr).astype(np.float64)
    size = max(counts.shape)
    counts = np.pad(counts, ((0, size - counts.shape[0]), (0, size - counts.shape[1])))
    inter = np.diag(counts)
    union = counts.sum(0) + counts.sum(1) - inter
    present = union > 0
    return {"sem_acc": float(inter.sum() / gt.size), "sem_miou": float((inter[present] / union[present]).mean())}

class Sam2Segmenter:
    """SAM 2.1 large automatic masks, flattened into a partition."""

    metrics = staticmethod(partition_metrics)

    def __init__(self, device, points_per_side=32):
        from segesr.utils.sam_utils import load_sam2
        self.generator = load_sam2("large", device=device, points_per_side=points_per_side, points_per_batch=64)

    def __call__(self, image):
        import torch
        from segesr.utils.sam_utils import sam2_autocast
        with torch.inference_mode(), sam2_autocast(self.generator):
            anns = self.generator.generate(image)
        return masks_to_partition([ann["segmentation"] for ann in anns], image.shape[:2])

class Mask2FormerSegmenter:
    """Mask2Former Swin-L semantic segmentation (ADE20K), at the size of its image processor."""

    metrics = staticmethod(lambda gt, sr, **_: semantic_metrics(gt, sr))

    def __init__(self, device, model_dir):
        from huggingface_hub import snapshot_download
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        if not os.path.isdir(model_dir):
            snapshot_download(M2F_REPO, local_dir=model_dir)
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_dir)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model_dir).to(device).eval()

    def __call__(self, image):
        import torch
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        labels = self.processor.post_process_semantic_segmentation(outputs, target_sizes=[image.shape[:2]])[0]
        return labels.cpu().numpy().astype(np.int32)

def load_rgb(path):
    from PIL import Image
    return np.array(Image.open(path).convert("RGB"))

def gt_labels(segmenter, path, cache_dir):
    """Label map of a GT image, computed once and cached."""

    cached = Path(cache_dir) / f"{Path(path).stem}.npz"
    if cached.exists():
        return np.load(cached)["labels"]
    labels = segmenter(load_rgb(path))
    cached.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"{cached}.tmp.npz", labels=labels.astype(np.uint16))
    os.replace(f"{cached}.tmp.npz", cached)
    return labels

def average(per_image):
    keys = [k for k in per_image[0] if k != "image"]
    return {k: float(np.nanmean([m[k] for m in per_image])) for k in keys}

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Segmentation-based hallucination metrics of SR outputs against the GT.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--names", nargs="+", required=True, help="Models: preset/datasets/output/<name>/<dataset>/<sample>")
    parser.add_argument("--segmenters", nargs="+", choices=["sam2", "m2f"], default=["sam2", "m2f"])
    parser.add_argument("--output_root", default="preset/datasets/output")
    parser.add_argument("--gt_dir", default=None, help="Default: preset/datasets/test_datasets/<dataset>/test_HR")
    parser.add_argument("--sample", default="sample00")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N images (by name) of the dataset.")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU for a segment to be found in the other image.")
    parser.add_argument("--min_area", type=float, default=0.0005, help="Smallest segment, as a fraction of the image.")
    parser.add_argument("--points_per_side", type=int, default=32, help="Point grid of the SAM 2 generator.")
    parser.add_argument("--m2f_dir", default="preset/models/mask2former-swin-large-ade")
    parser.add_argument("--cache_dir", default="preset/datasets/seg_cache")
    parser.add_argument("--output_dir", default="metrics", help="Results go to <output_dir>/<dataset>/seghall_<name>.json")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)

def main(argv=None):
    args = parse_args(argv)
    gt_dir = Path(args.gt_dir or f"preset/datasets/test_datasets/{args.dataset}/test_HR")
    images = sorted(p.name for p in gt_dir.iterdir() if not p.name.startswith("."))[:args.limit]
    names = []
    for name in args.names:
        sr_dir = Path(args.output_root) / name / args.dataset / args.sample
        missing = [image for image in images if not (sr_dir / image).exists()]
        if missing:
            print(f"skip {name}/{args.dataset}: {len(missing)} of {len(images)} outputs missing in {sr_dir}")
        else:
            names.append(name)

    print(f"## seghall {args.dataset}: {' '.join(names)}", flush=True)
    per_image = {name: [{"image": image} for image in images] for name in names}
    for kind in args.segmenters:
        segmenter = (Sam2Segmenter(args.device, args.points_per_side) if kind == "sam2"
                     else Mask2FormerSegmenter(args.device, args.m2f_dir))
        cache = Path(args.cache_dir) / args.dataset / kind
        for i, image in enumerate(images):
            gt = gt_labels(segmenter, gt_dir / image, cache)
            for name in names:
                sr = segmenter(load_rgb(Path(args.output_root) / name / args.dataset / args.sample / image))
                per_image[name][i].update(segmenter.metrics(gt, sr, iou_threshold=args.iou, min_area=args.min_area))
            if (i + 1) % 10 == 0 or i + 1 == len(images):
                print(f"{kind}: {i + 1}/{len(images)}", flush=True)
        del segmenter

    save_dir = Path(args.output_dir) / args.dataset
    save_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        results = average(per_image[name])
        with open(save_dir / f"seghall_{name}.json", "w") as f:
            json.dump({args.dataset: list(results.items())}, f, indent=4)
        with open(save_dir / f"perimage_seghall_{name}.json", "w") as f:
            json.dump(per_image[name], f)
        print(f"{name} on {args.dataset} ({len(images)} images): " + "  ".join(f"{k}={v:.4f}" for k, v in results.items()))

if __name__ == "__main__":
    main()
