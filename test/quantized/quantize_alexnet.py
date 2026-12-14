"""Export or evaluate FP16 and calibrated W8A8 pruned AlexNet checkpoints."""

import argparse
from contextlib import closing
from itertools import islice
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from eval_alexnet import (
    CHECKPOINTS,
    HuggingFaceValidation,
    evaluate,
    load_alexnet,
    local_validation_samples,
)

INT8_FILE = "alexnet_pruned_int8_w8a8.pt"
FP16_FILE = "alexnet_pruned_fp16.pt"
INT8_FORMAT = "symmetric_w8a8_per_output_weight_scale_v1"
FP16_FORMAT = "fp16_weights_fp32_lrn_v1"


def convolution_layers(model):
    return {
        name: layer for name, layer in model.named_modules()
        if isinstance(layer, nn.Conv2d)
    }


def symmetric_scale(peak):
    scale = peak / 127
    return torch.where(scale > 0, scale, torch.ones_like(scale))


def to_int8(tensor, scale):
    return (tensor / scale).round().clamp(-127, 127).to(torch.int8)


@torch.inference_mode()
def calibrate(model, batches, device):
    layers = convolution_layers(model)
    peaks = {name: torch.zeros((), device=device) for name in layers}

    def observe(name):
        def hook(_layer, args):
            peaks[name] = torch.maximum(peaks[name], args[0].abs().amax())
        return hook

    handles = [layer.register_forward_pre_hook(observe(name)) for name, layer in layers.items()]
    try:
        for images, _ in batches:
            model(images.to(device))
    finally:
        for handle in handles:
            handle.remove()
    return {name: symmetric_scale(peak).cpu() for name, peak in peaks.items()}


@torch.no_grad()
def make_int8_checkpoint(model, input_scales):
    quantized = {}
    for name, layer in convolution_layers(model).items():
        weight = layer.weight.detach().cpu()
        weight_scale = symmetric_scale(weight.abs().amax(dim=(1, 2, 3), keepdim=True))
        input_scale = input_scales[name]
        bias_scale = input_scale * weight_scale.flatten()
        bias = (layer.bias.detach().cpu().double() / bias_scale.double()).round()
        if (bias < -(2**31)).any() or (bias >= 2**31).any():
            raise OverflowError(f"INT32 bias out of range for {name}")
        quantized[name] = {
            "weight": to_int8(weight, weight_scale),
            "weight_scale": weight_scale.flatten(),
            "input_scale": input_scale,
            "bias": bias.to(torch.int32),
        }
    return quantized


@torch.no_grad()
def apply_int8_simulation(model, quantized):
    """Apply exported quantization grids using float convolution for evaluation."""
    def quantize_input(scale):
        def hook(_layer, args):
            x = args[0]
            return (to_int8(x, scale).to(x.dtype) * scale,)
        return hook

    for name, layer in convolution_layers(model).items():
        data = quantized[name]
        device = layer.weight.device
        weight_scale = data["weight_scale"].to(device)
        input_scale = data["input_scale"].to(device)
        layer.weight.copy_(data["weight"].to(device) * weight_scale[:, None, None, None])
        layer.bias.copy_(data["bias"].to(device) * (input_scale * weight_scale))
        layer.register_forward_pre_hook(quantize_input(input_scale))
    return model


class FP32LocalResponseNorm(nn.LocalResponseNorm):
    def forward(self, x):
        return super().forward(x.float()).to(x.dtype)


def prepare_fp16(model):
    for name, layer in list(model.named_children()):
        if isinstance(layer, nn.LocalResponseNorm):
            model.add_module(name, FP32LocalResponseNorm(layer.size, layer.alpha, layer.beta, layer.k))
    return model.half()


class InferenceModel(nn.Module):
    def __init__(self, model, input_dtype=torch.float32):
        super().__init__()
        self.model = model
        self.input_dtype = input_dtype

    def forward(self, images):
        logits = self.model(images.to(self.input_dtype))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Model produced NaN or infinite logits")
        return logits.float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path, help="Calibrate, evaluate and write new checkpoints")
    mode.add_argument("--checkpoint-dir", type=Path, help="Evaluate existing checkpoints without writing files")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--calibration-count", type=int, help="Images for new calibration (default: 512)")
    parser.add_argument("--limit", type=int, help="Evaluate only this many images after calibration")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.checkpoint_dir is not None and args.calibration_count is not None:
        parser.error("--checkpoint-dir uses the calibration count stored in the checkpoint")
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable in this PyTorch environment")
        torch.backends.cudnn.allow_tf32 = False

    folder = args.parquet_dir
    if (folder / "data").is_dir():
        folder = folder / "data"
    files = sorted(folder.glob("validation-*.parquet"))
    if not files:
        parser.error(f"No validation-*.parquet files in {folder}")
    if args.checkpoint_dir is not None:
        int8_path = args.checkpoint_dir / INT8_FILE
        fp16_path = args.checkpoint_dir / FP16_FILE
        for path in (int8_path, fp16_path):
            if not path.is_file():
                parser.error(f"Checkpoint not found: {path}")
        int8 = torch.load(int8_path, map_location="cpu", weights_only=True)
        fp16 = torch.load(fp16_path, map_location="cpu", weights_only=True)
        if int8.get("format") != INT8_FORMAT or fp16.get("format") != FP16_FORMAT:
            parser.error("Unexpected INT8 or FP16 checkpoint format")
        calibration_count = int8["calibration_count"]
    else:
        calibration_count = 512 if args.calibration_count is None else args.calibration_count

    if not 1 <= calibration_count < 50_000:
        parser.error("Calibration count must be between 1 and 49,999")
    remaining = 50_000 - calibration_count
    if args.limit is not None and not 1 <= args.limit <= remaining:
        parser.error(f"--limit must be between 1 and {remaining}")
    limit = remaining if args.limit is None else args.limit
    model, mean, classes = load_alexnet(CHECKPOINTS["pruned"])
    model.to(device)
    metadata = {"mean_image": torch.from_numpy(mean), "wnids": classes}
    if args.checkpoint_dir is not None:
        for path, checkpoint in ((int8_path, int8), (fp16_path, fp16)):
            if checkpoint["wnids"] != classes or not torch.equal(checkpoint["mean_image"], metadata["mean_image"]):
                parser.error(f"Checkpoint classes or mean image do not match AlexNet: {path}")
        print(f"Loaded checkpoints. Skipping {calibration_count} calibration images.", flush=True)
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    def batches_for(rows):
        return DataLoader(HuggingFaceValidation(rows, mean, classes, None), batch_size=args.batch_size)

    def report(name, inference):
        print(f"{name}: evaluating on {device}...", flush=True)
        with closing(local_validation_samples(files)) as rows:
            batches = batches_for(islice(rows, calibration_count, calibration_count + limit))
            count, top1, top5 = evaluate(inference, batches, device, show_progress=True)
        if count != limit:
            raise ValueError(f"Expected {limit} evaluation images, read {count}")
        print(f"{name}: N={count}, Top-1={top1:.2f}%, Top-5={top5:.2f}%", flush=True)

    report("pruned FP32", InferenceModel(model))
    if args.checkpoint_dir is not None:
        quantized = int8["layers"]
    else:
        print(f"Calibrating INT8 with the first {calibration_count} images...", flush=True)
        with closing(local_validation_samples(files)) as rows:
            input_scales = calibrate(model, batches_for(islice(rows, calibration_count)), device)
        quantized = make_int8_checkpoint(model, input_scales)
    report("pruned INT8 W8A8 simulation", InferenceModel(apply_int8_simulation(model, quantized)))
    if args.output_dir is not None:
        int8_path = args.output_dir / INT8_FILE
        torch.save({
            **metadata,
            "format": INT8_FORMAT,
            "calibration_count": calibration_count,
            "layers": quantized,
        }, int8_path)
        print(f"Saved {int8_path}", flush=True)
    del model, quantized

    model, _, _ = load_alexnet(CHECKPOINTS["pruned"])
    prepare_fp16(model)
    if args.checkpoint_dir is not None:
        model.load_state_dict(fp16["state_dict"])
    model.to(device)
    report("pruned FP16 (FP32 LRN)", InferenceModel(model, torch.float16))
    if args.output_dir is not None:
        fp16_path = args.output_dir / FP16_FILE
        torch.save({
            **metadata,
            "format": FP16_FORMAT,
            "state_dict": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
        }, fp16_path)
        print(f"Saved {fp16_path}", flush=True)


if __name__ == "__main__":
    main()
