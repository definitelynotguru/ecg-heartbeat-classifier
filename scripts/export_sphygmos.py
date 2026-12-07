"""Export a SphygmosNet checkpoint to the dependency-free C++ runtime format.

Emits two files:
  <out>.bin   — all fp32 tensor bytes concatenated in manifest order
  <out>.txt   — text manifest: tensor table + flat op tape (one op per line)

BatchNorm is folded into adjacent conv/linear weights at export time, so the C++
runtime only implements: conv1d, gelu, push, add_pop, se, pool_concat,
aux_affine_gelu, linear_gelu, linear. The op tape is the exact compute graph;
the runtime is a tape interpreter with a residual stack and two registers
(main activation tensor, aux embedding vector).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ecg_classifier.models.sphygmosnet import SphygmosConfig, SphygmosNet


def fold_conv_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple[np.ndarray, np.ndarray]:
    """Fold BN into conv weights: returns (W[cout,cin,k], b[cout]) float32 numpy."""
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    invstd = 1.0 / np.sqrt(var + bn.eps)
    scale = gamma * invstd
    w_folded = w * scale[:, None, None]
    b_folded = beta - mean * scale
    return w_folded.astype(np.float32), b_folded.astype(np.float32)


def fold_bn_affine_into_linear(bn: nn.BatchNorm1d, lin: nn.Linear) -> tuple[np.ndarray, np.ndarray]:
    """Fold BN(x) then Linear into a single linear: y = W(diag(s)(x-m)) + b."""
    gamma = bn.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn.running_var.detach().cpu().numpy().astype(np.float64)
    invstd = 1.0 / np.sqrt(var + bn.eps)
    s = gamma * invstd  # per-input-feature scale, plus shift beta
    w = lin.weight.detach().cpu().numpy().astype(np.float64)  # (out, in)
    # x_bn = (x - mean) * s + beta ; y = W x_bn + b
    w_f = w * s[None, :]
    b_f = lin.bias.detach().cpu().numpy().astype(np.float64) + (w * (beta - mean * s)[None, :]).sum(axis=1)
    return w_f.astype(np.float32), b_f.astype(np.float32)


class TapeWriter:
    def __init__(self) -> None:
        self.tensors: dict[str, np.ndarray] = {}
        self.ops: list[str] = []
        self.order: list[str] = []

    def add_tensor(self, name: str, arr: np.ndarray) -> str:
        arr = np.ascontiguousarray(arr.astype(np.float32))
        self.tensors[name] = arr
        self.order.append(name)
        return name

    def conv(self, tag: str, conv: nn.Conv1d, bn: nn.BatchNorm1d) -> None:
        w, b = fold_conv_bn(conv, bn)
        wn = self.add_tensor(f"{tag}.w", w)
        bn_ = self.add_tensor(f"{tag}.b", b)
        pad = conv.padding[0]
        self.ops.append(
            f"op conv1d w={wn} b={bn_} stride={conv.stride[0]} pad={pad} dilation={conv.dilation[0]}"
        )

    def linear(self, tag: str, lin: nn.Linear, suffix: str) -> None:
        w = lin.weight.detach().cpu().numpy().astype(np.float32)
        b = lin.bias.detach().cpu().numpy().astype(np.float32)
        wn = self.add_tensor(f"{tag}.w", w)
        bn_ = self.add_tensor(f"{tag}.b", b)
        self.ops.append(f"op {suffix} w={wn} b={bn_}")

    def se(self, tag: str, se: nn.Module) -> None:
        fc1w = se.fc1.weight.detach().cpu().numpy().astype(np.float32)
        fc1b = se.fc1.bias.detach().cpu().numpy().astype(np.float32)
        fc2w = se.fc2.weight.detach().cpu().numpy().astype(np.float32)
        fc2b = se.fc2.bias.detach().cpu().numpy().astype(np.float32)
        n1w = self.add_tensor(f"{tag}.fc1w", fc1w)
        n1b = self.add_tensor(f"{tag}.fc1b", fc1b)
        n2w = self.add_tensor(f"{tag}.fc2w", fc2w)
        n2b = self.add_tensor(f"{tag}.fc2b", fc2b)
        self.ops.append(f"op se fc1w={n1w} fc1b={n1b} fc2w={n2w} fc2b={n2b}")


def export_model(
    model: SphygmosNet,
    out_prefix: Path,
    input_length: int = 256,
    class_multipliers: np.ndarray | None = None,
) -> None:
    """Export to the C++ op-tape format.

    If class_multipliers (validation-tuned, applied post-softmax in training eval) are given,
    they are baked EXACTLY into the final linear layer as a log-space bias shift:
    argmax(softmax(z) * m) == argmax(z + log m), so the deployed engine reproduces the
    benchmarked tuned system bit-for-bit with zero runtime cost.
    """
    model.eval()
    tw = TapeWriter()

    # aux path: BN + Linear + GELU folded into one affine + gelu
    bn_aux: nn.BatchNorm1d = model.aux_net[0]
    lin_aux: nn.Linear = model.aux_net[1]
    w_aux, b_aux = fold_bn_affine_into_linear(bn_aux, lin_aux)
    tw.add_tensor("aux_embed.w", w_aux)
    tw.add_tensor("aux_embed.b", b_aux)
    tw.ops.append("op aux_affine_gelu w=aux_embed.w b=aux_embed.b")

    # stem
    tw.conv("stem", model.stem[0], model.stem[1])
    tw.ops.append("op gelu")

    # stages
    for si, stage in enumerate(model.stages):
        bi = 0
        for item in stage:
            if isinstance(item, nn.Sequential):
                # downsample conv+bn+gelu
                tw.conv(f"stage{si}.down", item[0], item[1])
                tw.ops.append("op gelu")
            else:
                # residual block
                tw.ops.append("op push")
                tw.conv(f"stage{si}.b{bi}.c1", item.conv1, item.bn1)
                tw.ops.append("op gelu")
                tw.conv(f"stage{si}.b{bi}.c2", item.conv2, item.bn2)
                tw.se(f"stage{si}.b{bi}", item.se)
                tw.ops.append("op add_pop")
                tw.ops.append("op gelu")
                bi += 1

    tw.ops.append("op pool_concat")

    # head: linear+gelu, dropout (skip), linear
    lin1: nn.Linear = model.head[0]
    lin2: nn.Linear = model.head[3]
    tw.linear("head1", lin1, "linear_gelu")
    if class_multipliers is not None:
        mult = np.asarray(class_multipliers, dtype=np.float64).reshape(-1)
        if mult.shape[0] != model.config.num_classes:
            raise ValueError(f"class_multipliers len {mult.shape[0]} != num_classes {model.config.num_classes}")
        mult = np.clip(mult, 1e-6, None)
        log_m = np.log(mult)
        with torch.no_grad():
            lin2.bias.add_(torch.from_numpy(log_m.astype(np.float32)).to(lin2.bias.device))
        print(f"baked class multipliers into final bias: {[round(float(m), 4) for m in class_multipliers]}")
    tw.linear("head2", lin2, "linear")

    # write bin + manifest
    bin_path = out_prefix.with_suffix(".bin")
    txt_path = out_prefix.with_suffix(".txt")
    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    with open(bin_path, "wb") as f:
        for name in tw.order:
            arr = tw.tensors[name]
            flat = arr.reshape(-1)
            offsets[name] = (cursor, int(flat.size))
            f.write(flat.tobytes())
            cursor += int(flat.size)

    lines: list[str] = ["# sphygmos weights v1"]
    lines.append(
        f"input: in_channels={model.config.in_channels} length={input_length} num_aux={model.config.num_aux} num_classes={model.config.num_classes}"
    )
    lines.append(f"tensors: {len(tw.order)}")
    for name in tw.order:
        arr = tw.tensors[name]
        off, cnt = offsets[name]
        shape = "x".join(str(d) for d in arr.shape)
        lines.append(f"tensor {name} shape={shape} offset={off} count={cnt}")
    lines.append(f"ops: {len(tw.ops)}")
    lines.extend(tw.ops)
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {bin_path} ({cursor * 4} bytes, {len(tw.order)} tensors) and {txt_path} ({len(tw.ops)} ops)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="", help="path to trained .pt checkpoint (empty = random init, for validation)")
    ap.add_argument("--out", required=True, help="output prefix (writes .bin/.txt)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--input-length", type=int, default=256)
    args = ap.parse_args()

    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        mp = payload["model_payload"]
        if mp.get("model_type") != "sphygmosnet":
            raise ValueError(f"checkpoint is not a sphygmosnet: {mp.get('model_type')}")
        cfg = SphygmosConfig.from_dict(mp["sphygmos_config"])
        model = SphygmosNet(cfg)
        model.load_state_dict(payload["model_state_dict"])
        print(f"loaded checkpoint {args.checkpoint} (epoch={payload.get('epoch')}, valMF1={payload.get('val_macro_f1')})")
    else:
        torch.manual_seed(args.seed)
        model = SphygmosNet()
        # force BN running stats to non-trivial values so folding is genuinely exercised
        for m in model.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.running_mean.uniform_(-0.3, 0.3)
                m.running_var.uniform_(0.5, 1.5)
        print("random-init model (validation mode)")

    export_model(model, Path(args.out), input_length=args.input_length)


if __name__ == "__main__":
    main()
