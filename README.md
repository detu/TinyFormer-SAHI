# tinyformer-sahi

> **This is the `mnn` branch**, kept for reference. The [`main`](https://github.com/detu/TinyFormer-SAHI) branch
> runs TinyFormer with ONNX Runtime's WebGPU execution provider (Vulkan): faster, and the model runs unchanged in
> fp32, with no `make_fp16_safe.py` rewrite or CPU decoder needed.

[TinyFormer](https://github.com/LibreYOLO/libreyolo) inference on large images with the **SAHI** method (Slicing
Aided Hyper Inference), running on [MNN](https://github.com/alibaba/MNN) with a **CUDA** or **Vulkan** backend
(one per build), or on the CPU.

TinyFormer is LibreYOLO's DEIMv2-derived YOLO-DETR hybrid for tiny objects. This program is built like the `mnn`
branch of [yolov9-sahi](https://github.com/detu/yolov9-sahi/tree/mnn): same command line, same inputs (images,
directories) and same outputs (annotated images with a detection panel, optional CSV). Only the model-specific
steps differ (preprocessing and decoding, see below).

You only need the model's **.onnx** file. On first use it is converted to MNN's format (`model.mnn`, next to the
`.onnx`) by MNN's own converter, which is built together with the program.

## How it works

1. **Slicing** – the image is cut into overlapping slices of the model's input size (default 640×640, 20 % overlap;
   the last slice in each row/column is moved back so it ends at the image border). With `--full`, the whole image is
   added as one more region so large objects are found too.
2. **Preprocessing** – as LibreYOLO does it for TinyFormer: each region is resized straight to the square input
   (no letterbox) with Pillow's bilinear filter, RGB, ImageNet mean/std. Slices are square, so only the whole image
   (`--full`) and images smaller than a slice are stretched, exactly as LibreYOLO stretches a whole image.
3. **Inference** – regions are run one per call with a static export (or in batches of the exported batch size, or
   `--batch` for a dynamic export) on the selected MNN backend.
4. **Decoding** – as LibreYOLO's DEIM/D-FINE postprocess: sigmoid of the class logits, the top `--max-det` (300)
   (query, class) pairs over all queries and classes, kept above `--conf`; boxes are normalized `cx, cy, w, h`.
   No NMS: TinyFormer predicts one box per object (`--iou` turns on an optional NMS within a region).
5. **Merging across slices** – as in the SAHI library: greedy non-maximum *merging* (NMM) with the IOS metric
   (intersection over the smaller box), so an object cut by a slice edge becomes one box again. `--merge nms` and
   `--match iou` give plain NMS instead.

Preprocessing and decoding are parallelised with OpenMP; the next image is decoded and the previous result is drawn
and saved in the background.

## Model

The model comes from [LibreYOLO](https://github.com/LibreYOLO/libreyolo), exported to ONNX with a **static**
shape (the CLI's default):

```bash
pip install libreyolo
libreyolo export --model LibreTinyFormers.pt --format onnx --imgsz 640   # or your own checkpoint
```

(From Python, pass `dynamic=False`: `model.export(format="onnx", imgsz=640, dynamic=False)`; there the default is
dynamic.) The batch size is read from the model's input shape, so a static export runs one region per call; a model
exported with `--batch N` runs N. `--batch` only applies to models with a dynamic batch dimension. If you do use a
dynamic export, export it with `--dynamic --batch 2`: TinyFormer's decoder repeats its anchors per image only when
traced with a batch above 1. A model traced at batch 1 accepts a larger batch but computes it wrongly; the program
checks this on start-up (all batch slots must agree) and falls back to one region per call, with a note.

The ONNX model has one input `images` (batch × 3 × 640 × 640) and two outputs: `pred_logits` (batch × 300 ×
classes, raw logits) and `pred_boxes` (batch × 300 × 4, `cx, cy, w, h` in 0–1). The class names and input size are
read from the ONNX file's metadata (also when you pass the converted `.mnn` and the `.onnx` of the same name is next
to it); without metadata, class names come from `--names`.

License: LibreYOLO's TinyFormer code is Apache-2.0; the released weights carry the Apache-2.0 + DINOv3 License
dual license (the backbones are DINOv3-lineage), see LibreYOLO.

### Preparing a new model (step by step)

Do this for every new or retrained TinyFormer model (e.g. a new `best.pt`):

1. **Export to ONNX** with a static shape, at the size you trained with:

   ```bash
   libreyolo export --model best.pt --format onnx --imgsz 640
   ```

   This writes `best.onnx`, with the class names and input size in its metadata.

2. **CPU only?** You're done: `./build-cpu/tinyformer_sahi best.onnx images/ -o out`.

3. **GPU (Vulkan or CUDA):** make the model fp16-safe, with a few images like your real ones for calibration
   (3–10 typical scenes are enough; whole images, the script also takes 640×640 slices from them):

   ```bash
   pip install onnx onnxruntime numpy pillow
   python tools/make_fp16_safe.py best.onnx --calib scenes/img1.jpg scenes/img2.jpg scenes/img3.jpg
   ```

   It prints what it changed and checks the result against the original model, then writes two files next to it:
   `best_fp16safe.onnx` (backbone + encoder, runs on the GPU) and `best_fp16safe.decoder.onnx` (decoder, runs on
   the CPU). Keep the two files together.

4. **Run** the fp16-safe model; the first run converts both files to `.mnn`:

   ```bash
   ./build-vulkan/tinyformer_sahi best_fp16safe.onnx images/ -o out
   ```

   The start-up line should say `Backend: MNN, Vulkan + decoder on CPU (fp32)`.

5. **Check once** that the GPU agrees with the CPU on one of your images: the two runs should give the same
   detections, with scores within about 0.03.

   ```bash
   ./build-vulkan/tinyformer_sahi best_fp16safe.onnx test.jpg --csv gpu.csv -o gpu.jpg
   ./build-vulkan/tinyformer_sahi best.onnx test.jpg --backend cpu --csv cpu.csv -o cpu.jpg
   ```

After retraining, start again at step 1: the rewritten files belong to one set of weights. Don't run the original
`best.onnx` on the GPU; it gives `test run failed: non-finite outputs` (see below).

### GPU backends (fp16)

MNN's CUDA and Vulkan backends run the model in fp16 (`--precision normal`), and TinyFormer as exported doesn't
survive that. On a GPU it shows up as `test run failed: non-finite outputs`, or as the same box with score 1.00 in
every slice; the CPU backend runs in fp32 and is not affected. The causes, found with MNN's Vulkan backend:

- LayerNorm/RMSNorm inputs reach ~300 in the DINOv3 backbone and decoder: their squares overflow fp16.
- Attention logits reach ~200: `exp()` overflows fp16, and the GPU softmax, which sums ~1600 exponentials in fp16,
  loses the small terms (45% error); its LayerNorm/ReduceMean kernels lose ~5% the same way, compounding over the
  12 backbone blocks.
- The decoder carries `inf` for anchors outside the image, and its deformable attention computes gather indices
  (`y * W + x`, up to ~6400) and sampling positions in floating point, which fp16 can't hold (off by up to 4).

`tools/make_fp16_safe.py` rewrites the ONNX model so the backbone and encoder (almost all of the compute) run
correctly in fp16, and splits off the decoder, which the program then runs on the CPU in fp32:

- each norm gets its input scaled by a calibrated power of two (norms are scale-invariant), and its means are
  computed as a MatMul with a column of 1/d (GPU matrix kernels accumulate accurately);
- softmax becomes `exp(x - max) / sum`, the sum again as a MatMul;
- `inf` constants become 1e4, and `log(a / b)` becomes `log(a) - log(b)`;
- the decoder is written to `<name>.decoder.onnx`; the program finds it next to the model and runs it on the CPU.

In fp32 the rewritten model gives the same results as the original (the script checks before saving). On MNN's
Vulkan backend it matches the CPU result closely (scores within ~0.01, boxes within a pixel).

```bash
pip install onnx onnxruntime numpy pillow
python tools/make_fp16_safe.py best.onnx --calib img1.jpg img2.jpg
#   -> best_fp16safe.onnx (backbone + encoder, GPU) and best_fp16safe.decoder.onnx (decoder, CPU)
./build-vulkan/tinyformer_sahi best_fp16safe.onnx images/ -o out
#   Backend: MNN, Vulkan + decoder on CPU (fp32) | ...
```

Pass a few images like your real ones to `--calib` (whole images; 640×640 slices are taken from them too). Keep both
files together; `--no-split` keeps the decoder in one file (it will then run on the GPU, in fp16, less accurately).

## Requirements

- CMake ≥ 3.18, a C++17 compiler, OpenCV (core, imgproc, imgcodecs, dnn), OpenMP
- **CUDA backend:** the CUDA toolkit (`nvcc`). cuDNN is **not** needed.
- **Vulkan backend:** nothing at build time (MNN ships its own Vulkan headers); a Vulkan driver at run time.

```bash
sudo apt install build-essential cmake libopencv-dev
```

## Build

```bash
git clone --recursive -b mnn https://github.com/detu/TinyFormer-SAHI.git
cd TinyFormer-SAHI
# (already cloned without --recursive?  git submodule update --init)

# CUDA (+ CPU), the default
cmake -B build
cmake --build build -j 2

# or Vulkan (+ CPU)
cmake -B build-vulkan -DTINYFORMER_VULKAN=ON
cmake --build build-vulkan -j 2

# or CPU only
cmake -B build-cpu -DTINYFORMER_CUDA=OFF
cmake --build build-cpu -j 2
```

Only **one** GPU backend can be built: `TINYFORMER_CUDA` and `TINYFORMER_VULKAN` cannot both be `ON` (CMake stops
with an error; turning Vulkan on switches the CUDA default off). The CPU backend is always included, so
`--backend cpu` works in every build. Use a separate build directory per backend. Builds are Release by default.

The MNN submodule (pinned at 3.6.2) is configured and built automatically, including `MNNConvert`. The first build
takes a while; on machines with little RAM keep `-j` low (`-j 2`) — an out-of-memory kill shows up as
`Error 137` / `Killed`.

| CMake option | Default | Meaning |
|---|---|---|
| `TINYFORMER_CUDA` | `ON` | Build MNN's CUDA backend |
| `TINYFORMER_VULKAN` | `OFF` | Build MNN's Vulkan backend |
| `TINYFORMER_CUDA_ARCH` | *(nvidia-smi)* | GPU compute capability to compile for, e.g. `8.9` (RTX 40xx / RTX Ada laptop GPUs), `8.6` (RTX 30xx), `12.0` (RTX 50xx) |
| `TINYFORMER_CUDA_NATIVE_ARCH` | `ON` | Compile the CUDA kernels only for that one GPU (much faster build) |
| `TINYFORMER_NVCC` | *(search)* | Path to `nvcc` |

`nvcc` is searched on `PATH`, in `$CUDA_HOME`, `$CUDA_PATH`, `/usr/local/cuda` and `/usr/local/cuda-*` (newest
first), so it does not need to be on `PATH` (common on WSL2).

## Usage

```bash
./build/tinyformer_sahi <model.onnx|model.mnn> <image|dir> [<image|dir> ...] [options]
```

```bash
# One image -> output.jpg
./build/tinyformer_sahi models/LibreTinyFormers.onnx big_image.jpg

# A folder (recursively) -> out/<name>_det.jpg, plus all detections as CSV
./build/tinyformer_sahi models/LibreTinyFormers.onnx images/ -r -o out --csv detections.csv

# Vulkan build, whole image as an extra region, own class names
./build-vulkan/tinyformer_sahi models/LibreTinyFormers.onnx images/ --full -n classes.txt
```

The model is loaded once and every image is processed with it. `.png` inputs are converted to JPEG (in memory,
quality 95) before detection, and their outputs are saved as `<name>_det.jpg`. Output boxes are drawn with a label
(class name and score), colored per class: each class id always gets the same color, and the label text switches
between black and white for readability. A panel in the top-right corner lists all detections of the image (class
name and confidence, highest first, with a swatch of the class color); if they don't fit in the image height, the
last line says how many more there are. `--no-panel` turns it off.

| Option | Default | Meaning |
|---|---|---|
| `-o, --output` | `output.jpg` / `output/` | Output file (one image) or directory (several images) |
| `--csv <file>` | | Write all detections (`image,class_id,class_name,score,x1,y1,x2,y2`) |
| `-n, --names <file>` | model metadata | Class names, one per line: line 1 = class 0, line 2 = class 1, … |
| `-r, --recursive` | | Scan directories recursively |
| `-q, --quiet` | | Don't print each detection's class name and confidence |
| `--no-panel` | | Don't list the detections (class name and confidence) in the top-right corner of the output image |
| `-d, --backend` | `auto` | `cuda` or `vulkan` (whichever was built), or `cpu`; `auto` = the GPU backend if it works here, else CPU |
| `--precision` | `normal` | `normal`, `high`, or `low` (fp16 where the backend supports it) |
| `-b, --batch` | `8` | Regions per inference run for dynamic-batch models (a static export uses its own batch, usually 1) |
| `-t, --threads` | all cores | CPU backend threads and pre/post-processing threads |
| `--fp16` | | Convert the `.onnx` with fp16 weights (`model.fp16.mnn`) |
| `--reconvert` | | Convert again even if the `.mnn` is up to date |
| `-s, --size` | model | Model input size (a multiple of 32) |
| `--slice` | input size | Slice size |
| `--overlap` | `0.2` | Slice overlap ratio |
| `--full` | | Also detect on the whole image |
| `--conf` | `0.25` | Confidence threshold |
| `--max-det` | `300` | Detections kept per region: top-K (query, class) pairs |
| `--iou` | `0` (off) | Class-aware NMS IoU threshold within a region |
| `--merge` | `nmm` | Cross-slice merging: `nmm` (merge boxes) or `nms` (keep the best) |
| `--match` | `ios` | Overlap metric for merging: `ios` or `iou` |
| `--match-thresh` | `0.5` | Overlap above which boxes are merged |
| `--in` | the only input | Input tensor name |
| `--logits`, `--boxes` | `pred_logits`, `pred_boxes` | Output tensor names |

## Troubleshooting

- **`test run failed: non-finite outputs`**, or identical boxes with score 1.00 in every slice, on CUDA/Vulkan –
  fp16 overflow; convert the model with `tools/make_fp16_safe.py` (see *GPU backends (fp16)*), or use `--backend cpu`.
- **`batch 8 gives wrong results with this model`** – a dynamic export traced at batch 1; use a static export, or
  export with `--dynamic --batch 2` (see *Model*). Until then it runs one region per call.
- **`nvcc not found`** – install the CUDA toolkit or pass `-DTINYFORMER_NVCC=/usr/local/cuda/bin/nvcc`; or build the
  Vulkan backend instead: `-DTINYFORMER_CUDA=OFF -DTINYFORMER_VULKAN=ON`.
- **`Error generating file ... MNN_Cuda_Main_generated_*.cu.o`** – nvcc failed on one of MNN's CUDA files; the real
  message is a few lines above it (rebuild with `cmake --build build -j 1 2>&1 | tee build.log` to see it clearly).
  - `Unsupported gpu architecture 'compute_60'` (CUDA 13): the GPU architecture was not known while configuring.
    It is now read from `nvidia-smi`; otherwise pass it, e.g. `-DTINYFORMER_CUDA_ARCH=8.9`, in a **new** build
    directory.
  - `cutlass/matrix.h: ... has no member named 'set_slice3x3'` (GCC 14 and newer): a typo in MNN's bundled CUTLASS
    that newer GCC rejects. Handled automatically (`-Wno-template-body` is passed to the host compiler).
  - `Killed` / `Error 137` / `cicc died`: out of memory; MNN's CUTLASS kernels are heavy to compile. Use `-j 1`.
- **`Warning: cuda backend not available here; MNN uses CPU`** – the CUDA driver/GPU is not visible (check
  `nvidia-smi`). Under WSL2, `/usr/lib/wsl/lib` must be on the library path.
- **Vulkan under WSL2** uses the Dozen (D3D12) driver, which works but is slower than CUDA.
- **Different results with `--precision low`** – fp16 can shift the decoder's top-300 query selection slightly;
  use `normal` (or `high`) to match LibreYOLO most closely.

## License

MNN (the `MNN/` submodule) is licensed under Apache-2.0. TinyFormer code in LibreYOLO is Apache-2.0; its weights
are dual-licensed Apache-2.0 + DINOv3 License (see LibreYOLO).
