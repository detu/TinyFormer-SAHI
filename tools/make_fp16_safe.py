#!/usr/bin/env python3
"""Make a LibreYOLO TinyFormer ONNX model safe to run in fp16 (MNN Vulkan / CUDA).

GPU backends run TinyFormer in fp16 (precision "normal"). Several of its values
don't fit fp16 (largest finite value 65504), so the GPU returns NaN, or the
same box with score 1.00 in every slice:

  * LayerNorm / RMSNorm inputs reach ~300 in TinyFormer's DINOv3 backbone and
    decoder. Their squares (up to ~80,000), and the sums of squares that the
    norm averages, overflow to inf.
  * The decoder's anchor table holds +inf for anchors outside the image, and
    the inverse sigmoid computes log(x / (1 - x)) with a quotient up to 1e5.
  * Attention logits reach ~200; exp() of them overflows fp16.

This script rewrites the graph so that every value stays in fp16 range. The
rewritten model gives the same results in fp32 up to rounding:

  * norm(x)  ->  norm(k * x) with epsilon * k^2, for a power of two k <= 1
    calibrated per norm layer (LayerNorm and RMSNorm are scale-invariant, so
    this is exact up to rounding)
  * the norms' means are computed as a MatMul with a column of 1/d, written out
    in plain ops: GPU backends sum those accurately, while their fp16
    LayerNorm / ReduceMean kernels lose ~5% per norm, which compounds through
    the 12 backbone blocks until every score is 1.00
  * +-inf in constants -> +-1e4 (sigmoid(1e4) is exactly 1 in fp32 and fp16)
  * log(a / b) -> log(a) - log(b)
  * softmax(x) -> exp(x - max) / sum, the sum as a MatMul with a column of
    ones: attention logits reach ~200 (exp overflows fp16), and GPU fp16
    softmax kernels lose the small terms when summing ~1600 exponentials

The decoder's deformable attention computes gather indices and sampling
positions in floating point, which fp16 can't hold precisely (off by up to 4
positions). So by default the model is also split: the backbone and encoder
(almost all of the compute) go to <output>, which runs on the GPU, and the
decoder to <output stem>.decoder.onnx, which the program runs on the CPU in
fp32 (it picks the file up by its name).

Usage:
  pip install onnx onnxruntime numpy pillow
  python tools/make_fp16_safe.py best.onnx [best_fp16safe.onnx] [--calib img1.jpg img2.jpg ...]

Calibration images should look like your real ones (a few are enough); without
--calib a synthetic image is used. The output keeps the model's metadata, and
the script checks the rewritten model against the original before saving.
"""

import argparse
import math
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

FP16_MAX = 65504.0
# Targets after scaling: element magnitude and sum of squares well inside fp16
MAX_TARGET = 16.0
SUMSQ_TARGET = 2048.0
MARGIN = 4.0  # headroom over what calibration saw


def load_inputs(paths, size):
    from PIL import Image

    mean = np.array([0.485, 0.456, 0.406], np.float32) * 255
    std = np.array([0.229, 0.224, 0.225], np.float32) * 255

    def prep(img):
        a = np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), np.float32)
        return ((a - mean) / std).transpose(2, 0, 1)[None].copy()

    xs = []
    for p in paths:
        im = Image.open(p)
        w, h = im.size
        xs.append(prep(im))  # whole image, as LibreYOLO resizes it
        if w >= size and h >= size:  # and SAHI-style slices at native resolution
            for x, y in [(0, 0), (w // 2 - size // 2, h // 2 - size // 2), (w - size, h - size)]:
                xs.append(prep(im.crop((x, y, x + size, y + size))))
    if not xs:
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        rng = np.random.default_rng(0)
        img = np.stack([np.sin(xx / 37 + c) * np.cos(yy / 23 - c) for c in range(3)], -1) * 1.5
        img += rng.standard_normal(img.shape).astype(np.float32) * 0.5
        xs.append(img.transpose(2, 0, 1)[None].astype(np.float32))
    return xs


def batch_like(x, inp):
    b = inp.type.tensor_type.shape.dim[0]
    n = b.dim_value if b.dim_value > 0 else 1
    return np.repeat(x, n, axis=0)


def run(model, inputs, outputs=None):
    m = onnx.ModelProto()
    m.CopyFrom(model)
    if outputs is not None:
        del m.graph.output[:]
        m.graph.output.extend([helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, None) for o in outputs])
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return [sess.run(None, {name: batch_like(x, model.graph.input[0])}) for x in inputs]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("output", nargs="?")
    ap.add_argument("--calib", nargs="*", default=[], help="calibration images")
    ap.add_argument("--no-split", action="store_true",
                    help="keep the decoder in the model (default: write it as <output>.decoder.onnx, run on the CPU)")
    args = ap.parse_args()
    out_path = args.output or args.model.rsplit(".onnx", 1)[0] + "_fp16safe.onnx"

    model = onnx.load(args.model)
    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for i in n.input:
            cons.setdefault(i, []).append(n)
    inits = {t.name: t for t in g.initializer}

    def const_value(name):
        if name in inits:
            return numpy_helper.to_array(inits[name])
        n = prod.get(name)
        if n is not None and n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value":
            return numpy_helper.to_array(n.attribute[0].t)
        return None

    dims = model.graph.input[0].type.tensor_type.shape.dim
    size = dims[2].dim_value or 640

    # --- find the norms -------------------------------------------------------
    # LayerNormalization nodes, and RMSNorms exported as
    # x -> Pow(2) -> ReduceMean -> Add(eps) -> Sqrt -> Div(1, .) -> Mul(x, .)
    norms = []  # (kind, x, nodes...)
    for n in g.node:
        if n.op_type == "LayerNormalization":
            norms.append(("ln", n.input[0], n))
        elif n.op_type == "Pow":
            e = const_value(n.input[1])
            if e is None or e.size != 1 or float(e.ravel()[0]) != 2.0:
                continue
            x = n.input[0]
            try:
                rm = cons[n.output[0]][0]
                add = cons[rm.output[0]][0]
                sq = cons[add.output[0]][0]
                div = cons[sq.output[0]][0]
                mul = cons[div.output[0]][0]
            except (KeyError, IndexError):
                continue
            if (rm.op_type, add.op_type, sq.op_type, div.op_type, mul.op_type) != ("ReduceMean", "Add", "Sqrt", "Div", "Mul"):
                continue
            eps_name = add.input[1] if add.input[0] == rm.output[0] else add.input[0]
            eps = const_value(eps_name)
            if eps is None or x not in mul.input:
                continue
            norms.append(("rms", x, n, add, eps_name, float(eps.ravel()[0]), mul))

    # --- calibrate --------------------------------------------------------------
    inputs = load_inputs(args.calib, size)
    xs = sorted({nm[1] for nm in norms})
    stats = {x: [0.0, 0.0] for x in xs}  # max |x|, max mean(x^2) over the last axis
    for outs in run(model, inputs, xs):
        for x, v in zip(xs, outs):
            stats[x][0] = max(stats[x][0], float(np.abs(v).max()))
            stats[x][1] = max(stats[x][1], float((v.astype(np.float64) ** 2).mean(axis=-1).max()))
    ref = run(model, inputs)

    def scale_for(x, dim):
        mx, msq = stats[x]
        mx, msq = mx * MARGIN, msq * MARGIN * MARGIN
        k = 1.0
        while k > 2.0**-12 and (mx * k > MAX_TARGET or msq * k * k * dim > SUMSQ_TARGET):
            k *= 0.5
        return k

    # --- rewrite ----------------------------------------------------------------
    new_nodes, new_inits = [], []
    insert_before = {}  # node name -> nodes to insert before it
    shapes = {vi.name: vi for vi in onnx.shape_inference.infer_shapes(model).graph.value_info}

    def last_dim(x):
        vi = shapes.get(x)
        if vi is not None:
            d = vi.type.tensor_type.shape.dim
            if d and d[-1].dim_value > 0:
                return d[-1].dim_value
        return 1024

    changed = 0
    report = []
    replace = {}  # node name -> nodes that take its place
    for i, nm in enumerate(norms):
        kind, x = nm[0], nm[1]
        d = last_dim(x)
        k = scale_for(x, d)
        # x * k (skipped when k == 1)
        if k != 1.0:
            kname = f"fp16safe_k{i}"
            xs_name = f"{x}_fp16safe_{i}"
            new_inits.append(numpy_helper.from_array(np.array(k, np.float32), kname))
            pre = [helper.make_node("Mul", [x, kname], [xs_name], name=f"fp16safe/scale_{i}")]
        else:
            xs_name, pre = x, []
        # Means over the last axis as a MatMul with a column of 1/d: GPU
        # backends accumulate those accurately, unlike their fp16 LayerNorm /
        # ReduceMean kernels (sequential fp16 sums lose ~5% over 384 values)
        wname = f"fp16safe_mean{i}"
        new_inits.append(numpy_helper.from_array(np.full((d, 1), 1.0 / d, np.float32), wname))
        if kind == "ln":
            node = nm[2]
            eps = next((a.f for a in node.attribute if a.name == "epsilon"), 1e-5)
            axis = next((a.i for a in node.attribute if a.name == "axis"), -1)
            if axis not in (-1, len(shapes[x].type.tensor_type.shape.dim) - 1 if x in shapes else -1):
                continue
            t = f"{node.name}_fp16safe"
            ename = f"fp16safe_eps{i}"
            new_inits.append(numpy_helper.from_array(np.array(eps * k * k, np.float32), ename))
            seq = pre + [
                helper.make_node("MatMul", [xs_name, wname], [t + "_mean"], name=t + "/mean"),
                helper.make_node("Sub", [xs_name, t + "_mean"], [t + "_xc"], name=t + "/center"),
                helper.make_node("Mul", [t + "_xc", t + "_xc"], [t + "_sq"], name=t + "/square"),
                helper.make_node("MatMul", [t + "_sq", wname], [t + "_var"], name=t + "/var"),
                helper.make_node("Add", [t + "_var", ename], [t + "_vareps"], name=t + "/eps"),
                helper.make_node("Sqrt", [t + "_vareps"], [t + "_std"], name=t + "/std"),
                helper.make_node("Div", [t + "_xc", t + "_std"], [t + "_norm"], name=t + "/norm"),
            ]
            out = node.output[0]
            has_bias = len(node.input) > 2 and node.input[2]
            seq.append(helper.make_node("Mul", [t + "_norm", node.input[1]], [t + "_scaled" if has_bias else out], name=t + "/gamma"))
            if has_bias:
                seq.append(helper.make_node("Add", [t + "_scaled", node.input[2]], [out], name=t + "/beta"))
            replace[node.name] = seq
        else:
            pow_n, add, eps_name, eps, mul = nm[2], nm[3], nm[4], nm[5], nm[6]
            insert_before.setdefault(pow_n.name, []).extend(pre)
            pow_n.input[0] = xs_name
            for j, inp in enumerate(mul.input):
                if inp == x:
                    mul.input[j] = xs_name
            ename = f"fp16safe_eps{i}"
            new_inits.append(numpy_helper.from_array(np.array(eps * k * k, np.float32), ename))
            for j, inp in enumerate(add.input):
                if inp == eps_name:
                    add.input[j] = ename
            # ReduceMean(x^2, last axis, keepdims) -> MatMul(x^2, 1/d)
            rm = cons[pow_n.output[0]][0]
            rm_axes = next((list(a.ints) for a in rm.attribute if a.name == "axes"), None)
            keep = next((a.i for a in rm.attribute if a.name == "keepdims"), 1)
            if rm_axes in ([-1], [len(shapes[x].type.tensor_type.shape.dim) - 1] if x in shapes else [-1]) and keep == 1 and len(rm.input) == 1:
                rm.op_type = "MatMul"
                del rm.attribute[:]
                rm.input.append(wname)
        changed += 1
        report.append((kind, stats[x][0], k))

    # +-inf in float constants -> +-1e4
    n_inf = 0
    for t in g.initializer:
        if t.data_type == onnx.TensorProto.FLOAT:
            a = numpy_helper.to_array(t)
            if not np.all(np.isfinite(a)):
                a = np.nan_to_num(a, nan=0.0, posinf=1e4, neginf=-1e4).astype(np.float32)
                t.CopyFrom(numpy_helper.from_array(a, t.name))
                n_inf += 1
    for n in g.node:
        if n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value":
            t = n.attribute[0].t
            if t.data_type == onnx.TensorProto.FLOAT:
                a = numpy_helper.to_array(t)
                if not np.all(np.isfinite(a)):
                    a = np.nan_to_num(a, nan=0.0, posinf=1e4, neginf=-1e4).astype(np.float32)
                    t.CopyFrom(numpy_helper.from_array(a, t.name))
                    n_inf += 1

    # log(a / b) -> log(a) - log(b), where the quotient is only used by the Log
    n_log = 0
    for n in list(g.node):
        if n.op_type != "Log":
            continue
        d = prod.get(n.input[0])
        if d is None or d.op_type != "Div" or len(cons.get(d.output[0], [])) != 1:
            continue
        a, b = d.input
        la, lb = f"{a}_fp16safe_log", f"{b}_fp16safe_log"
        insert_before.setdefault(n.name, []).extend([
            helper.make_node("Log", [a], [la], name=f"{n.name}_fp16safe_a"),
            helper.make_node("Log", [b], [lb], name=f"{n.name}_fp16safe_b"),
        ])
        n.op_type = "Sub"
        n.input[:] = [la, lb]
        n_log += 1

    # softmax(x) -> e / sum(e) with e = exp(x - max(x)) and the sum as a MatMul
    # with a column of ones. Attention logits reach ~200, and exp() of them
    # overflows fp16; and GPU fp16 softmax kernels sum ~1600 exponentials one
    # by one, so small terms vanish below the rounding step of the growing sum
    # (MNN Vulkan: 45% error). Where the softmax axis length is unknown, only
    # the max is subtracted.
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 17)
    n_sm = n_sm_full = 0
    for n in list(g.node):
        if n.op_type != "Softmax":
            continue
        axis = next((a.i for a in n.attribute if a.name == "axis"), -1 if opset >= 13 else 1)
        x = n.input[0]
        rank = len(shapes[x].type.tensor_type.shape.dim) if x in shapes else 0
        last = axis == -1 or (rank and axis == rank - 1)
        mx, sub = f"{x}_fp16safe_max{n_sm}", f"{x}_fp16safe_shift{n_sm}"
        if opset >= 18:
            ax = f"fp16safe_axes{n_sm}"
            new_inits.append(numpy_helper.from_array(np.array([axis], np.int64), ax))
            red = helper.make_node("ReduceMax", [x, ax], [mx], keepdims=1, name=f"{n.name}_fp16safe_max")
        else:
            red = helper.make_node("ReduceMax", [x], [mx], axes=[axis], keepdims=1, name=f"{n.name}_fp16safe_max")
        seq = [red, helper.make_node("Sub", [x, mx], [sub], name=f"{n.name}_fp16safe_sub")]
        dl = last_dim(x) if last and x in shapes else 0
        known = last and x in shapes and shapes[x].type.tensor_type.shape.dim[-1].dim_value > 0
        if known:
            ones = f"fp16safe_ones{n_sm}"
            new_inits.append(numpy_helper.from_array(np.ones((dl, 1), np.float32), ones))
            e, sm = f"{x}_fp16safe_exp{n_sm}", f"{x}_fp16safe_sum{n_sm}"
            seq += [
                helper.make_node("Exp", [sub], [e], name=f"{n.name}_fp16safe_exp"),
                helper.make_node("MatMul", [e, ones], [sm], name=f"{n.name}_fp16safe_sum"),
                helper.make_node("Div", [e, sm], [n.output[0]], name=f"{n.name}_fp16safe_div"),
            ]
            replace[n.name] = seq
            n_sm_full += 1
        else:
            insert_before.setdefault(n.name, []).extend(seq)
            n.input[0] = sub
        n_sm += 1

    nodes = []
    for n in g.node:
        nodes.extend(insert_before.get(n.name, []))
        if n.name in replace:
            nodes.extend(replace[n.name])
        else:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    g.initializer.extend(new_inits)
    # Remove Div nodes whose output is now unused
    used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
    keep = [n for n in g.node if not (n.op_type == "Div" and all(o not in used for o in n.output))]
    del g.node[:]
    g.node.extend(keep)
    onnx.checker.check_model(model)

    # --- check ------------------------------------------------------------------
    got = run(model, inputs)
    worst = [0.0] * len(ref[0])
    for r, o in zip(ref, got):
        for j, (a, b) in enumerate(zip(r, o)):
            if not np.all(np.isfinite(b)):
                sys.exit("error: the rewritten model gives non-finite outputs; not saved")
            worst[j] = max(worst[j], float(np.abs(a - b).max()))
    names = [o.name for o in g.output]

    print(f"Norm layers rewritten: {changed} of {len(norms)} "
          f"({sum(1 for r in report if r[0] == 'ln')} LayerNorm, {sum(1 for r in report if r[0] == 'rms')} RMSNorm)")
    if report:
        top = max(report, key=lambda r: r[1])
        print(f"  largest norm input {top[1]:.1f} -> scaled by 1/{int(round(1 / top[2]))}")
    print(f"Constants with inf replaced: {n_inf} | log(a/b) rewritten: {n_log} | softmax rewritten: {n_sm} ({n_sm_full} with a MatMul sum)")
    print("Max |difference| to the original in fp32 (" + str(len(inputs)) + " inputs): "
          + ", ".join(f"{n} {w:.2e}" for n, w in zip(names, worst)))
    if args.no_split:
        onnx.save(model, out_path)
        print(f"Saved {out_path}")
        return
    split(model, out_path)


def split(model, out_path):
    """Write the model as backbone+encoder (out_path) and decoder
    (<stem>.decoder.onnx). The decoder's deformable attention computes gather
    indices (y * W + x, up to ~6400) and sampling positions in floating point;
    in fp16 those are off by up to 4 positions, so it must run in fp32. The
    program runs the first part on the GPU and the decoder on the CPU."""
    import os
    import tempfile
    import onnx.utils

    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    feats = []
    for n in g.node:
        if not n.name.startswith("/model/decoder/"):
            continue
        for i in n.input:
            p = prod.get(i)
            if p is not None and p.name.startswith("/model/encoder/") and i not in feats:
                feats.append(i)
    if not feats:
        onnx.save(model, out_path)
        print(f"Saved {out_path} (no encoder/decoder boundary found; not split)")
        return
    dec_path = out_path.rsplit(".onnx", 1)[0] + ".decoder.onnx"
    outs = [o.name for o in g.output]
    with tempfile.TemporaryDirectory() as tmp:
        full = os.path.join(tmp, "full.onnx")
        onnx.save(model, full)
        onnx.utils.extract_model(full, out_path, [g.input[0].name], feats)
        onnx.utils.extract_model(full, dec_path, feats, outs)
    # Keep the metadata (class names, input size) on both parts; check the split
    parts = []
    for p in (out_path, dec_path):
        m = onnx.load(p)
        del m.metadata_props[:]
        m.metadata_props.extend(model.metadata_props)
        onnx.save(m, p)
        parts.append(m)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    x = np.random.default_rng(0).standard_normal(
        [d.dim_value or 1 for d in g.input[0].type.tensor_type.shape.dim]).astype(np.float32)
    a = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"]).run(None, {g.input[0].name: x})
    f = ort.InferenceSession(out_path, so, providers=["CPUExecutionProvider"]).run(None, {g.input[0].name: x})
    b = ort.InferenceSession(dec_path, so, providers=["CPUExecutionProvider"]).run(None, dict(zip(feats, f)))
    if max(float(np.abs(u - v).max()) for u, v in zip(a, b)) > 1e-4:
        sys.exit("error: the split model doesn't match the whole model; use --no-split")
    print(f"Saved {out_path} (backbone + encoder: GPU) and {dec_path} (decoder: CPU, fp32)")


if __name__ == "__main__":
    main()
