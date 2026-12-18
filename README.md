# TinyFormer-SAHI

[TinyFormer](https://github.com/LibreYOLO/libreyolo) inference on large images with the **SAHI** method (Slicing
Aided Hyper Inference), running on [ONNX Runtime](https://onnxruntime.ai) with its **WebGPU execution provider** —
the GPU through Vulkan on Linux (AMD, NVIDIA, Intel) — or on the CPU.

- **The model is LibreYOLO's `.onnx` export, used as it is**: no conversion, no rewrite.
- **The GPU runs the model in fp32**, so the results match the CPU (and LibreYOLO): on a 4056×3040 image
  (48 slices), all detections matched with boxes overlapping 99.96 % on average and scores within 0.005.
- ONNX Runtime keeps a few small ops on the CPU (shape computations, the decoder's top-K query selection); the
  DINOv3 backbone, encoder and decoder layers run on the GPU.

The command line and outputs follow the `mnn` branch of [yolov9-sahi](https://github.com/detu/yolov9-sahi/tree/mnn):
same options, annotated images with a detection panel, optional CSV.

**Other branch:** [`mnn`](https://github.com/detu/TinyFormer-SAHI/tree/mnn) runs on
[MNN](https://github.com/alibaba/MNN) (CUDA, Vulkan or CPU). MNN's GPU backends compute in fp16, which TinyFormer
doesn't survive as exported, so that branch needs `tools/make_fp16_safe.py` to rewrite the model and runs the
decoder on the CPU. It is slower than this version and kept for reference.

## How it works

1. **Slicing** – the image is cut into overlapping slices of the model's input size (default 640×640, 20 % overlap;
   the last slice in each row/column is moved back so it ends at the image border). With `--full`, the whole image is
   added as one more region so large objects are found too.
2. **Preprocessing** – as LibreYOLO does it for TinyFormer: each region is resized straight to the square input
   (no letterbox) with Pillow's bilinear filter, RGB, ImageNet mean/std. Slices are square, so only the whole image
   (`--full`) and images smaller than a slice are stretched, exactly as LibreYOLO stretches a whole image.
3. **Inference** – one region per call (LibreYOLO's TinyFormer export has batch 1) with ONNX Runtime on WebGPU, or
   on the CPU.
4. **Decoding** – as LibreYOLO's TinyFormer postprocess: sigmoid of the class logits, the top `--max-det` (300)
   (query, class) pairs over all queries and classes, kept above `--conf`; boxes are normalized `cx, cy, w, h`.
   No NMS: TinyFormer predicts one box per object (`--iou` turns on an optional NMS within a region). Boxes are
   clipped to their region (LibreYOLO doesn't clip; with slices, a box running past its slice would disturb the
   merge).
5. **Merging across slices** – as in the SAHI library: greedy non-maximum *merging* (NMM) with the IOS metric
   (intersection over the smaller box), so an object cut by a slice edge becomes one box again. `--merge nms` and
   `--match iou` give plain NMS instead.

Preprocessing and decoding are parallelised with OpenMP; the next image is decoded and the previous result is drawn
and saved in the background.

## Model

Export your LibreYOLO TinyFormer checkpoint to ONNX with a static shape (the CLI's default), at the size you trained
with:

```bash
pip install libreyolo
libreyolo export --model best.pt --format onnx --imgsz 640
```

That `best.onnx` is all the program needs: it has one input `images` (1 × 3 × 640 × 640) and two outputs,
`pred_logits` (1 × 300 × classes, raw logits) and `pred_boxes` (1 × 300 × 4, `cx, cy, w, h` in 0–1). The class
names and input size are read from its metadata; without metadata, class names come from `--names`. After
retraining, just export again.

License: LibreYOLO's TinyFormer code is Apache-2.0; the released weights carry the Apache-2.0 + DINOv3 License
dual license (the backbones are DINOv3-lineage), see LibreYOLO.

## Requirements

- CMake ≥ 3.18, a C++17 compiler, OpenCV (core, imgproc, imgcodecs, dnn), OpenMP
- For fetching ONNX Runtime at configure time: `python3` with `pip`, `git`, `unzip`
- For the GPU: a Vulkan driver for your GPU and the Vulkan loader (`libvulkan.so.1`)

```bash
sudo apt install build-essential cmake libopencv-dev python3-pip git unzip libvulkan1 mesa-vulkan-drivers
```

(`mesa-vulkan-drivers` is the Vulkan driver for AMD and Intel GPUs; NVIDIA's driver brings its own.) Check that
your GPU shows up with `vulkaninfo --summary` (package `vulkan-tools`).

## Build

```bash
git clone https://github.com/detu/TinyFormer-SAHI.git
cd TinyFormer-SAHI
cmake -B build
cmake --build build -j
```

The first configure runs `tools/get_onnxruntime.sh`, which puts ONNX Runtime 1.32.0 (C/C++ library) and its WebGPU
plugin 0.6.0 into `third_party/onnxruntime/` — both from Microsoft's official PyPI wheels (`onnxruntime`,
`onnxruntime-ep-webgpu`), the headers from the matching ONNX Runtime source tag. Run the script by hand to change
versions (`tools/get_onnxruntime.sh 1.32.0 0.6.0`), or use your own ONNX Runtime with
`-DONNXRUNTIME_ROOT=<dir with include/ and lib/>` (the WebGPU plugin, `libonnxruntime_providers_webgpu.so`, goes in
the same `lib/`). The program finds the libraries through its rpath; no `LD_LIBRARY_PATH` needed.

## Usage

```bash
./build/tinyformer_sahi <model.onnx> <image|dir> [<image|dir> ...] [options]
```

```bash
# One image -> output.jpg
./build/tinyformer_sahi best.onnx big_image.jpg

# A folder (recursively) -> out/<name>_det.jpg, plus all detections as CSV
./build/tinyformer_sahi best.onnx images/ -r -o out --csv detections.csv

# Force the GPU (error if there's none) or the CPU
./build/tinyformer_sahi best.onnx images/ --backend webgpu -o out
./build/tinyformer_sahi best.onnx images/ --backend cpu -o out
```

On start-up the program prints what runs, e.g.

```
Backend: ONNX Runtime 1.32.0, WebGPU (AMD GPU, Vulkan) | batch 1 (static export) | ...
```

With the default `--backend auto` it uses WebGPU if it finds a GPU, else the CPU (with a note saying why). The
first region of a run is slower: WebGPU compiles its shaders then.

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
| `-d, --backend` | `auto` | `webgpu`, `cpu`, or `auto` (WebGPU if a GPU is found, else CPU) |
| `--webgpu-plugin <file>` | next to `libonnxruntime.so` | WebGPU plugin library to load |
| `-b, --batch` | `8` | Regions per run for dynamic-batch models (a static export uses its own batch, usually 1) |
| `-t, --threads` | all cores | CPU threads (CPU backend, ops kept on the CPU, pre/post-processing) |
| `-s, --size` | model | Model input size (a multiple of 32) |
| `--slice` | input size | Slice size |
| `--overlap` | `0.2` | Slice overlap ratio |
| `--full` | | Also detect on the whole image |
| `--no-sahi` | | No slicing: run the whole image once and don't merge, as LibreYOLO's `predict` (see *Without SAHI*) |
| `--conf` | `0.25` | Confidence threshold |
| `--max-det` | `300` | Detections kept per region: top-K (query, class) pairs |
| `--iou` | `0` (off) | Class-aware NMS IoU threshold within a region |
| `--merge` | `nmm` | Cross-slice merging: `nmm` (merge boxes) or `nms` (keep the best) |
| `--match` | `ios` | Overlap metric for merging: `ios` or `iou` |
| `--match-thresh` | `0.5` | Overlap above which boxes are merged |
| `--in` | the only input | Input tensor name |
| `--logits`, `--boxes` | `pred_logits`, `pred_boxes` | Output tensor names |

## Without SAHI

```bash
./build/tinyformer_sahi best.onnx image.jpg --no-sahi -o out.jpg
```

`--no-sahi` runs the whole image once, resized to the 640×640 input, and keeps TinyFormer's boxes as they are (no
cross-slice merging) — the same as LibreYOLO's `LibreYOLO("best.onnx").predict("image.jpg")`, whose detections it
matches. It is as many times faster as SAHI has slices (48× for a 4056×3040 image), but small objects shrink with the
image (about 6× for 4056×3040) and may be missed. `--slice`, `--overlap` and `--full` don't apply.

## Speed

TinyFormer is a vision transformer (DINOv3 backbone, global attention over 1,600 patches in 12 blocks, plus a
deformable DETR decoder) and is several times slower per 640×640 slice than CNN detectors such as YOLOv9 — about
6× YOLOv9-s on the same CPU. SAHI multiplies that by the number of slices (a 4056×3040 image gives 48 slices at 20 %
overlap; `--overlap 0.1` gives 35), unless you run without it (`--no-sahi`, one run per image). The GPU makes the
biggest difference; check that the start-up line says `WebGPU`, not `CPU`.

## Troubleshooting

- **`Note: no GPU for WebGPU ...; running on the CPU`** – ONNX Runtime found no GPU to use. On Linux it lists GPUs
  from `/sys/class/drm`; Dawn (WebGPU) then needs a working Vulkan driver: check `vulkaninfo --summary`, install
  `libvulkan1` and `mesa-vulkan-drivers` (AMD/Intel) or the NVIDIA driver. In a container, pass the GPU through
  (`/dev/dri`, and `/sys` must show it).
- **`cannot load the WebGPU plugin`** – the plugin doesn't match the ONNX Runtime library (it needs ONNX Runtime
  ≥ 1.24.4) or is missing; run `tools/get_onnxruntime.sh` again, or pass `--webgpu-plugin <file>`.
- **`tools/get_onnxruntime.sh failed`** while configuring – run it by hand to see the error; it needs network
  access to PyPI and GitHub, `pip`, `git` and `unzip`.

## License

ONNX Runtime and its WebGPU plugin (fetched into `third_party/`, not part of this repository) are MIT-licensed by
Microsoft. TinyFormer code in LibreYOLO is Apache-2.0; its weights are dual-licensed Apache-2.0 + DINOv3 License
(see LibreYOLO).
