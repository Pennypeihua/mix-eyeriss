"""Compare three INT4 or INT8 schemes on pruned AlexNet."""

import argparse
import json
from contextlib import closing
from copy import deepcopy
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from eval_alexnet import CHECKPOINTS, HuggingFaceValidation, load_alexnet, local_validation_samples
from quantize_alexnet import convolution_layers


METHODS = ("power2", "minmax", "maxabs")
CALIBRATION_SIZE = 512
EVALUATION_SIZE = 50_000 - CALIBRATION_SIZE


def quantization_params(lower, upper, method, bits=8):
    qmax = (1 << (bits - 1)) - 1
    if method == "minmax":
        qmin = -qmax - 1
        lower = lower.clamp(max=0)
        upper = upper.clamp(min=0)
        scale = (upper - lower) / (qmax - qmin)
        scale = torch.where(scale > 0, scale, 1.0)
        zero_point = (qmin - lower / scale).round().clamp(qmin, qmax).to(torch.int32)
        zero_point = torch.where(upper > lower, zero_point, 0)
        return {"scale": scale, "zero_point": zero_point, "qmin": qmin, "qmax": qmax}

    scale = torch.maximum(lower.abs(), upper.abs()) / qmax
    scale = torch.where(scale > 0, scale, 1.0)
    params = {
        "scale": scale, "zero_point": torch.zeros_like(scale, dtype=torch.int32),
        "qmin": -qmax, "qmax": qmax,
    }
    if method == "power2":
        exponent = scale.log2().ceil().to(torch.int32)
        params.update(scale=torch.ldexp(torch.ones_like(scale), exponent), exponent=exponent)
    return params


def encode_int8(values, params):
    """Return signed codes in an int8 carrier, including when the grid is INT4."""
    return (
        ((values / params["scale"]).round() + params["zero_point"])
        .clamp(params["qmin"], params.get("qmax", 127))
        .to(torch.int8)
    )


def decode_int8(values, params):
    return (values.to(torch.float32) - params["zero_point"]) * params["scale"]


def pack_int4(values):
    """Pack signed two's-complement codes, low nibble first."""
    nibbles = values.contiguous().view(-1).to(torch.uint8) & 0x0F
    if nibbles.numel() % 2:
        nibbles = torch.cat((nibbles, nibbles.new_zeros(1)))
    return nibbles[::2] | (nibbles[1::2] << 4)


def unpack_int4(packed, shape):
    nibbles = torch.stack((packed & 0x0F, packed >> 4), dim=1).flatten()
    signed = ((nibbles.to(torch.int8) ^ 8) - 8)
    return signed[:shape.numel()].reshape(shape)


def activation_hook(params):
    def quantize(_layer, inputs):
        return (decode_int8(encode_int8(inputs[0], params), params),)
    return quantize


def collect_ranges(model, batches, device):
    ranges = {}

    def observe(name):
        def hook(_layer, inputs):
            lower, upper = torch.aminmax(inputs[0])
            if name in ranges:
                old_lower, old_upper = ranges[name]
                lower = torch.minimum(lower, old_lower)
                upper = torch.maximum(upper, old_upper)
            ranges[name] = lower, upper
        return hook

    handles = [
        layer.register_forward_pre_hook(observe(name))
        for name, layer in convolution_layers(model).items()
    ]
    count = 0
    try:
        for images, _ in batches:
            model(images.to(device))
            count += len(images)
    finally:
        for handle in handles:
            handle.remove()
    if count != CALIBRATION_SIZE:
        raise ValueError(f"Expected {CALIBRATION_SIZE} calibration images, read {count}")
    return ranges


def cpu_params(params):
    return {key: value.cpu() if isinstance(value, torch.Tensor) else value for key, value in params.items()}


def build_models(base, ranges, keep_checkpoints, bits=8):
    models = {"FP32 reference": base}
    checkpoints = {}
    for method in METHODS:
        weight_only = deepcopy(base)
        layers = {}
        for name, layer in convolution_layers(weight_only).items():
            w = layer.weight
            dims = (1, 2, 3)
            params = quantization_params(w.amin(dims, keepdim=True), w.amax(dims, keepdim=True), method, bits)
            integers = encode_int8(w, params)
            if torch.any((w == 0) & (integers != params["zero_point"])):
                raise RuntimeError(f"{method}: pruned zero was encoded incorrectly in {name}")
            w.copy_(decode_int8(integers, params))
            if keep_checkpoints:
                data = {"weight_params": cpu_params(params), "bias_fp32": layer.bias.cpu()}
                if bits == 4:
                    packed = pack_int4(integers)
                    if not torch.equal(unpack_int4(packed, integers.shape), integers):
                        raise RuntimeError(f"{method}: INT4 pack/unpack failed for {name}")
                    data.update(weight_packed=packed.cpu(), weight_shape=tuple(integers.shape))
                else:
                    data["weight"] = integers.cpu()
                layers[name] = data

        both = deepcopy(weight_only)
        for name, layer in convolution_layers(both).items():
            params = quantization_params(*ranges[name], method, bits)
            layer.register_forward_pre_hook(activation_hook(params))
            if keep_checkpoints:
                layers[name]["input_params"] = cpu_params(params)
        models[f"{method} W{bits}A32"] = weight_only
        models[f"{method} W{bits}A{bits}"] = both
        if keep_checkpoints:
            checkpoints[method] = layers
    return models, checkpoints


def compare(models, batches, device, expected):
    counts = torch.zeros((len(models), 2), dtype=torch.int64, device=device)
    valid = torch.ones(len(models), dtype=torch.bool, device=device)
    total = 0
    for images, targets in batches:
        images = images.to(device)
        targets = targets.to(device)[:, None]
        for index, model in enumerate(models.values()):
            logits = model(images)
            valid[index] &= torch.isfinite(logits).all()
            ranks = logits.topk(5, dim=1).indices
            matches = ranks.eq(targets)
            counts[index, 0] += matches[:, 0].sum()
            counts[index, 1] += matches.any(dim=1).sum()
        previous = total
        total += len(images)
        if total // 1000 > previous // 1000:
            print(f"Evaluated {total:,}/{expected:,} images on all {len(models)} models", flush=True)
    if total != expected:
        raise ValueError(f"Expected {expected} evaluation images, read {total}")
    results = {}
    for name, (top1, top5), finite in zip(models, counts.tolist(), valid.tolist()):
        if not finite:
            raise FloatingPointError(f"{name} produced non-finite logits")
        results[name] = {"images": total, "top1_correct": top1, "top5_correct": top5}
        print(f"{name}: N={total}, Top-1={100 * top1 / total:.2f}%, Top-5={100 * top5 / total:.2f}%", flush=True)
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Write the three new checkpoint files into a new directory")
    parser.add_argument("--bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=EVALUATION_SIZE)
    args = parser.parse_args()
    if not 1 <= args.limit <= EVALUATION_SIZE or args.batch_size < 1:
        parser.error(f"Use a positive batch size and --limit from 1 to {EVALUATION_SIZE}")
    if args.output_dir is not None and args.output_dir.exists():
        parser.error(f"Choose a new output directory: {args.output_dir} already exists")

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable in this PyTorch environment")
        torch.backends.cudnn.allow_tf32 = False
        print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
    folder = args.parquet_dir
    if (folder / "data").is_dir():
        folder = folder / "data"
    files = sorted(folder.glob("validation-*.parquet"))
    if not files:
        parser.error(f"No validation-*.parquet files in {folder}")

    model, mean, classes = load_alexnet(CHECKPOINTS["pruned"])
    model.to(device)

    def batches_for(rows):
        dataset = HuggingFaceValidation(rows, mean, classes, None)
        return DataLoader(dataset, batch_size=args.batch_size)

    print(f"Calibrating from {CALIBRATION_SIZE} FP32 images", flush=True)
    with closing(local_validation_samples(files)) as rows:
        ranges = collect_ranges(model, batches_for(islice(rows, CALIBRATION_SIZE)), device)
    models, checkpoints = build_models(model, ranges, args.output_dir is not None, args.bits)
    print(f"Evaluating {len(models)} models on the same {args.limit:,} images", flush=True)
    with closing(local_validation_samples(files)) as rows:
        batches = batches_for(islice(rows, CALIBRATION_SIZE, CALIBRATION_SIZE + args.limit))
        results = compare(models, batches, device, args.limit)

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True)
        report = args.output_dir / "accuracy.json"
        report.write_text(json.dumps({
            "device": str(device),
            "bits": args.bits,
            "calibration_images": CALIBRATION_SIZE,
            "results": results,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {report}", flush=True)
        for method, layers in checkpoints.items():
            path = args.output_dir / f"alexnet_pruned_{method}_int{args.bits}.pt"
            torch.save({
                "format": f"alexnet_pruned_int{args.bits}_comparison_v1",
                **({"weight_encoding": "signed_twos_complement_low_nibble_first"} if args.bits == 4 else {}),
                "method": method,
                "calibration_count": CALIBRATION_SIZE,
                "mean_image": torch.from_numpy(mean),
                "wnids": classes,
                "layers": layers,
            }, path)
            print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
