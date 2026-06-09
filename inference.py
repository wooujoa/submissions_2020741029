import argparse
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from model import MyModel


SLICE_COLS = [str(i) for i in range(1, 133)]

ROW_TO_CLASS = {
    ("Rt", "temporal area"): 0,
    ("Lt", "temporal area"): 1,
    ("Rt", "otitis media"): 2,
    ("Lt", "otitis media"): 3,
}


IMAGE_SIZE = 224

def normalize_task_name(x: str) -> str:
    return str(x).strip().lower()


def validate_stack_slices(stack_slices: int) -> int:
    if stack_slices < 1 or stack_slices % 2 == 0:
        raise ValueError("--stack_slices must be an odd integer >= 1.")
    return int(stack_slices)


def validate_roi_mode(roi_mode: str) -> str:
    roi_mode = str(roi_mode).strip().lower()
    if roi_mode not in {"none", "temporal"}:
        raise ValueError("--roi_mode must be one of: none, temporal")
    return roi_mode


def get_input_channels(stack_slices: int) -> int:
    return validate_stack_slices(stack_slices)


def load_checkpoint_payload(model_path: str, device: torch.device):
    try:
        return torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(model_path, map_location=device)


def resolve_inference_config(args, checkpoint):
    config = {
        "image_size": args.image_size,
        "stack_slices": args.stack_slices,
        "roi_mode": args.roi_mode,
        "roi_top_trim_ratio": args.roi_top_trim_ratio,
        "roi_bottom_trim_ratio": args.roi_bottom_trim_ratio,
        "roi_side_trim_ratio": args.roi_side_trim_ratio,
        "roi_foreground_threshold": args.roi_foreground_threshold,
        "thresholds": [
            args.rt_temporal_threshold,
            args.lt_temporal_threshold,
            args.rt_otitis_threshold,
            args.lt_otitis_threshold,
        ],
    }

    if isinstance(checkpoint, dict) and checkpoint.get("format") == "ensemble_v1":
        ckpt_cfg = checkpoint.get("inference_config", {})
        config.update({k: ckpt_cfg.get(k, config[k]) for k in config.keys()})
        print(f"[Checkpoint] packaged ensemble detected: {checkpoint.get('name', 'unnamed_ensemble')}")

    config["stack_slices"] = validate_stack_slices(int(config["stack_slices"]))
    config["roi_mode"] = validate_roi_mode(config["roi_mode"])
    return config


def build_runtime_models(checkpoint, args, input_channels: int, device: torch.device):
    if isinstance(checkpoint, dict) and checkpoint.get("format") == "ensemble_v1":
        models = []
        total_weight = None
        for spec in checkpoint["models"]:
            model = MyModel(
                backbone_name=str(spec.get("backbone_name", "convnext_tiny")),
                hidden_dim=int(spec.get("hidden_dim", 512)),
                dropout=float(spec.get("dropout", 0.4)),
                in_channels=input_channels,
                head_type=str(spec.get("head_type", "mlp")),
                csra_lambda=float(spec.get("csra_lambda", 0.2)),
                csra_temperatures=str(spec.get("csra_temperatures", "1,2,4,99")),
                decoder_layers=int(spec.get("decoder_layers", 1)),
                decoder_heads=int(spec.get("decoder_heads", 8)),
                decoder_ffn_dim=int(spec.get("decoder_ffn_dim", 2048)),
                decoder_dropout=float(spec.get("decoder_dropout", 0.1)),
                collaborative_dual_branch=bool(spec.get("collaborative_dual_branch", False)),
            ).to(device)
            model.load_state_dict(spec["state_dict"], strict=True)
            model.eval()

            if "class_weights" in spec:
                class_weights = torch.tensor(spec["class_weights"], dtype=torch.float32, device=device).view(1, 4)
                class_weights = torch.clamp(class_weights, min=0.0)
            else:
                weight = max(float(spec.get("weight", 1.0)), 0.0)
                class_weights = torch.full((1, 4), weight, dtype=torch.float32, device=device)

            total_weight = class_weights if total_weight is None else total_weight + class_weights
            models.append((str(spec.get("name", f"model_{len(models)+1}")), model, class_weights))
            print(
                f"[Checkpoint] loaded ensemble member {models[-1][0]} "
                f"(class_weights={class_weights.view(-1).tolist()}, head={spec.get('head_type', 'mlp')})"
            )

        if total_weight is None or torch.any(total_weight <= 0):
            raise RuntimeError("Packaged ensemble has no positive class weights.")
        return models, total_weight

    model = MyModel(
        backbone_name=args.backbone_name,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        in_channels=input_channels,
        head_type=args.head_type,
        csra_lambda=args.csra_lambda,
        csra_temperatures=args.csra_temperatures,
        decoder_layers=args.decoder_layers,
        decoder_heads=args.decoder_heads,
        decoder_ffn_dim=args.decoder_ffn_dim,
        decoder_dropout=args.decoder_dropout,
        collaborative_dual_branch=args.collaborative_dual_branch,
    ).to(device)
    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    unit_weight = torch.ones((1, 4), dtype=torch.float32, device=device)
    return [("single_model", model, unit_weight)], unit_weight


def make_inference_transforms(input_channels: int):
    mean = [0.5] * int(input_channels)
    std = [0.25] * int(input_channels)
    return transforms.Compose([transforms.Normalize(mean=mean, std=std)])


def resolve_existing_path(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]


def resolve_image_path(data_root: Path, no: int, slice_idx: int, split_hint: str = "val") -> Optional[Path]:
    p_ids = [str(int(no)), f"{int(no):03d}", f"{int(no):04d}", f"{int(no):05d}"]
    img_names = [
        f"{int(slice_idx):04d}.png",
        f"{int(slice_idx):03d}.png",
        f"{int(slice_idx)}.png",
        f"{int(slice_idx):04d}.PNG",
        f"{int(slice_idx):03d}.PNG",
        f"{int(slice_idx)}.PNG",
    ]

    split_candidates = []
    if split_hint:
        split_candidates.append(split_hint)
    split_candidates.extend(["val", "test", "hidden_test", "train", ""])

    for split in split_candidates:
        for p_id in p_ids:
            for img_name in img_names:
                if split:
                    candidates = [
                        data_root / split / p_id / "PNG" / img_name,
                        data_root / split / p_id / "png" / img_name,
                    ]
                else:
                    candidates = [
                        data_root / p_id / "PNG" / img_name,
                        data_root / p_id / "png" / img_name,
                    ]

                for p in candidates:
                    if p.exists():
                        return p
    return None


def load_gray_tensor(path: Path) -> torch.Tensor:
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)


def crop_temporal_roi(
    stack: torch.Tensor,
    roi_mode: str,
    top_trim_ratio: float,
    bottom_trim_ratio: float,
    side_trim_ratio: float,
    foreground_threshold: float,
) -> torch.Tensor:
    roi_mode = validate_roi_mode(roi_mode)
    if roi_mode == "none":
        return stack

    center = stack[stack.shape[0] // 2]
    mask = center > float(foreground_threshold)

    if bool(mask.any()):
        ys, xs = torch.where(mask)
        y0 = int(ys.min().item())
        y1 = int(ys.max().item()) + 1
        x0 = int(xs.min().item())
        x1 = int(xs.max().item()) + 1
    else:
        _, h, w = stack.shape
        y0, y1, x0, x1 = 0, h, 0, w

    h_box = max(y1 - y0, 1)
    w_box = max(x1 - x0, 1)

    trim_top = int(round(h_box * float(top_trim_ratio)))
    trim_bottom = int(round(h_box * float(bottom_trim_ratio)))
    trim_side = int(round(w_box * float(side_trim_ratio)))

    y0 = min(max(y0 + trim_top, 0), stack.shape[1] - 1)
    y1 = max(min(y1 - trim_bottom, stack.shape[1]), y0 + 1)
    x0 = min(max(x0 + trim_side, 0), stack.shape[2] - 1)
    x1 = max(min(x1 - trim_side, stack.shape[2]), x0 + 1)

    return stack[:, y0:y1, x0:x1]


def resize_stack_tensor(stack: torch.Tensor, image_size: int) -> torch.Tensor:
    stack = stack.unsqueeze(0)
    stack = torch.nn.functional.interpolate(stack, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return stack.squeeze(0)


def build_stacked_tensor(
    data_root: Path,
    no: int,
    slice_idx: int,
    image_size: int,
    stack_slices: int,
    split_hint: str,
    roi_mode: str = "none",
    roi_top_trim_ratio: float = 0.18,
    roi_bottom_trim_ratio: float = 0.10,
    roi_side_trim_ratio: float = 0.02,
    roi_foreground_threshold: float = 0.05,
) -> Optional[torch.Tensor]:
    stack_slices = validate_stack_slices(stack_slices)
    center_path = resolve_image_path(data_root, no, slice_idx, split_hint=split_hint)
    if center_path is None:
        return None

    radius = stack_slices // 2
    channels = []
    for off in range(-radius, radius + 1):
        p = resolve_image_path(data_root, no, slice_idx + off, split_hint=split_hint)
        if p is None:
            p = center_path
        channels.append(load_gray_tensor(p))

    stack = torch.stack(channels, dim=0)
    stack = crop_temporal_roi(
        stack=stack,
        roi_mode=roi_mode,
        top_trim_ratio=roi_top_trim_ratio,
        bottom_trim_ratio=roi_bottom_trim_ratio,
        side_trim_ratio=roi_side_trim_ratio,
        foreground_threshold=roi_foreground_threshold,
    )
    return resize_stack_tensor(stack, image_size)


class Inference4ClassDataset(Dataset):
    """
    One sample = one patient No and one slice.
    The model outputs all 4 labels at once.
    Later, output is written to each row according to R/L and Image number.
    """

    def __init__(
        self,
        template_csv: str,
        data_root: str,
        image_size: int = 224,
        stack_slices: int = 3,
        split_hint: str = "val",
        roi_mode: str = "none",
        roi_top_trim_ratio: float = 0.18,
        roi_bottom_trim_ratio: float = 0.10,
        roi_side_trim_ratio: float = 0.02,
        roi_foreground_threshold: float = 0.05,
    ):
        self.df = pd.read_csv(template_csv)
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.stack_slices = validate_stack_slices(stack_slices)
        self.split_hint = split_hint
        self.transform = make_inference_transforms(get_input_channels(self.stack_slices))
        self.roi_mode = validate_roi_mode(roi_mode)
        self.roi_top_trim_ratio = float(roi_top_trim_ratio)
        self.roi_bottom_trim_ratio = float(roi_bottom_trim_ratio)
        self.roi_side_trim_ratio = float(roi_side_trim_ratio)
        self.roi_foreground_threshold = float(roi_foreground_threshold)

        self.samples = []

        nos = sorted(self.df["No"].dropna().astype(int).unique().tolist())
        for no in nos:
            for col in SLICE_COLS:
                slice_idx = int(col)
                img = build_stacked_tensor(
                    self.data_root,
                    no,
                    slice_idx,
                    self.image_size,
                    self.stack_slices,
                    self.split_hint,
                    self.roi_mode,
                    self.roi_top_trim_ratio,
                    self.roi_bottom_trim_ratio,
                    self.roi_side_trim_ratio,
                    self.roi_foreground_threshold,
                )
                if img is None:
                    continue
                self.samples.append({"no": no, "slice_col": col, "slice_idx": slice_idx})

        print(f"[InferenceDataset] samples={len(self.samples)}")
        print(f"[InferenceDataset] stack_slices={self.stack_slices} (4-class model)")
        if self.roi_mode != "none":
            print(
                "[InferenceDataset] ROI temporal "
                f"(top_trim={self.roi_top_trim_ratio:.2f}, "
                f"bottom_trim={self.roi_bottom_trim_ratio:.2f}, "
                f"side_trim={self.roi_side_trim_ratio:.2f}, "
                f"fg_thr={self.roi_foreground_threshold:.3f})"
            )

        if len(self.samples) == 0:
            raise RuntimeError("No inference samples found. Check data_root/template_csv.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = build_stacked_tensor(
            data_root=self.data_root,
            no=s["no"],
            slice_idx=s["slice_idx"],
            image_size=self.image_size,
            stack_slices=self.stack_slices,
            split_hint=self.split_hint,
            roi_mode=self.roi_mode,
            roi_top_trim_ratio=self.roi_top_trim_ratio,
            roi_bottom_trim_ratio=self.roi_bottom_trim_ratio,
            roi_side_trim_ratio=self.roi_side_trim_ratio,
            roi_foreground_threshold=self.roi_foreground_threshold,
        )

        if image is None:
            raise RuntimeError(f"Image not found: No={s['no']}, slice={s['slice_idx']}")

        tensor = self.transform(image)

        return {
            "image": tensor,
            "no": torch.tensor(s["no"], dtype=torch.long),
            "slice_col": s["slice_col"],
        }


def collate_fn(batch):
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "no": torch.stack([b["no"] for b in batch], dim=0),
        "slice_col": [b["slice_col"] for b in batch],
    }


@torch.no_grad()
def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[Device] {device}")

    data_root = args.data_root
    if not os.path.exists(data_root):
        data_root = "../data"

    template_csv = args.template_csv
    if not os.path.exists(template_csv):
        template_csv = "../submission_template.csv"

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(args.model_path)

    checkpoint = load_checkpoint_payload(args.model_path, device)
    inference_cfg = resolve_inference_config(args, checkpoint)
    input_channels = get_input_channels(inference_cfg["stack_slices"])

    dataset = Inference4ClassDataset(
        template_csv=template_csv,
        data_root=data_root,
        image_size=inference_cfg["image_size"],
        stack_slices=inference_cfg["stack_slices"],
        split_hint=args.split_hint,
        roi_mode=inference_cfg["roi_mode"],
        roi_top_trim_ratio=inference_cfg["roi_top_trim_ratio"],
        roi_bottom_trim_ratio=inference_cfg["roi_bottom_trim_ratio"],
        roi_side_trim_ratio=inference_cfg["roi_side_trim_ratio"],
        roi_foreground_threshold=inference_cfg["roi_foreground_threshold"],
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    runtime_models, total_weight = build_runtime_models(
        checkpoint=checkpoint,
        args=args,
        input_channels=input_channels,
        device=device,
    )

    df = dataset.df.copy()

    # Fast row lookup: (No, R/L, Image number) -> row index
    row_lookup = {}
    for idx, row in df.iterrows():
        no = int(row["No"])
        side = str(row["R/L"]).strip()
        task = normalize_task_name(row["Image number"])
        row_lookup[(no, side, task)] = idx

    thresholds = np.array(inference_cfg["thresholds"], dtype=np.float32).reshape(1, 4)

    written = 0

    for batch in tqdm(loader, desc="Inference"):
        images = batch["image"].to(device, non_blocking=True)
        nos = batch["no"].cpu().numpy().astype(int)
        slice_cols = batch["slice_col"]

        probs_sum = None
        for _, model, class_weights in runtime_models:
            logits = model(images)
            probs = torch.sigmoid(logits.float())
            probs_sum = probs * class_weights if probs_sum is None else probs_sum + probs * class_weights
        probs = (probs_sum / total_weight).cpu().numpy()
        preds = (probs >= thresholds).astype(np.int64)

        for i in range(len(nos)):
            no = int(nos[i])
            col = slice_cols[i]

            for (side, task), class_idx in ROW_TO_CLASS.items():
                row_idx = row_lookup.get((no, side, task), None)
                if row_idx is None:
                    continue
                df.at[row_idx, col] = int(preds[i, class_idx])
                written += 1

    df.to_csv(args.output_csv, index=False)
    print(f"[Done] output saved: {args.output_csv}")
    print(f"[Done] written cells: {written}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--template_csv", type=str, default="submission_template.csv")
    parser.add_argument("--model_path", type=str, default="best_model.pth")
    parser.add_argument("--output_csv", type=str, default="submission_validation.csv")

    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--stack_slices", type=int, default=3)
    parser.add_argument("--roi_mode", type=str, default="none", choices=["none", "temporal"])
    parser.add_argument("--roi_top_trim_ratio", type=float, default=0.18)
    parser.add_argument("--roi_bottom_trim_ratio", type=float, default=0.10)
    parser.add_argument("--roi_side_trim_ratio", type=float, default=0.02)
    parser.add_argument("--roi_foreground_threshold", type=float, default=0.05)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--backbone_name", type=str, default="convnext_tiny", choices=["convnext_tiny", "densenet121"])
    parser.add_argument("--head_type", type=str, default="mlp", choices=["mlp", "csra", "ml_decoder"])
    parser.add_argument("--csra_lambda", type=float, default=0.2)
    parser.add_argument("--csra_temperatures", type=str, default="1,2,4,99")
    parser.add_argument("--decoder_layers", type=int, default=1)
    parser.add_argument("--decoder_heads", type=int, default=8)
    parser.add_argument("--decoder_ffn_dim", type=int, default=2048)
    parser.add_argument("--decoder_dropout", type=float, default=0.1)
    parser.add_argument("--collaborative_dual_branch", action="store_true")
    parser.add_argument("--split_hint", type=str, default="val")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--rt_temporal_threshold", type=float, default=0.5)
    parser.add_argument("--lt_temporal_threshold", type=float, default=0.5)
    parser.add_argument("--rt_otitis_threshold", type=float, default=0.5)
    parser.add_argument("--lt_otitis_threshold", type=float, default=0.5)

    parser.add_argument("--cpu", action="store_true")

    args = parser.parse_args()
    run(args)
