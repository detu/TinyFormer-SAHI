// Region preprocessing (square resize + normalization into a planar float
// tensor) and TinyFormer's DETR-style decode.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

// Per-channel normalization of the network input, channel by channel in the
// order the network expects: value = (pixel - mean[c]) / std[c].
// TinyFormer (every size runs a DINO-lineage ViT): RGB, ImageNet mean/std on
// 0..255 pixels, i.e. ((p / 255) - mean) / std.
struct InputNorm {
    bool bgr = false;  // channel 0 is blue, else red
    float mean[3] = {0.485f * 255.f, 0.456f * 255.f, 0.406f * 255.f};
    float std[3] = {0.229f * 255.f, 0.224f * 255.f, 0.225f * 255.f};

    static InputNorm imagenet() { return InputNorm{}; }
};

// How one image region maps onto the size x size network input. TinyFormer
// (as LibreYOLO runs it) resizes the image straight to a square, without
// letterboxing: x and y have their own scale. SAHI slices are square, so only
// the whole image (--full) and slices of images smaller than a slice are
// stretched, exactly as LibreYOLO stretches the whole image.
struct RegionXform {
    int rx, ry, rw, rh;  // region in the image
    float sx, sy;        // size / rw, size / rh
};

inline RegionXform make_xform(int x, int y, int w, int h, int size) {
    RegionXform t;
    t.rx = x; t.ry = y; t.rw = w; t.rh = h;
    t.sx = static_cast<float>(size) / w;
    t.sy = static_cast<float>(size) / h;
    return t;
}

// Resampling weights of Pillow's BILINEAR filter (what LibreYOLO uses): a
// triangle filter whose support grows with the downscale factor, so shrinking
// averages over the covered pixels (antialiasing) instead of sampling 2x2.
inline float to_u8(float v) {
    return v <= 0.f ? 0.f : v >= 255.f ? 255.f : std::floor(v + 0.5f);
}

struct ResampleAxis {
    std::vector<int> first;     // first source index per output pixel
    std::vector<int> count;     // number of source pixels per output pixel
    std::vector<float> weight;  // count[i] weights per output pixel, at i * max_count
    int max_count = 0;

    ResampleAxis(int in_size, int out_size) {
        const double scale = static_cast<double>(in_size) / out_size;
        const double filterscale = std::max(1.0, scale);
        const double support = 1.0 * filterscale;  // bilinear support is 1
        max_count = static_cast<int>(std::ceil(support)) * 2 + 1;
        first.resize(out_size);
        count.resize(out_size);
        weight.assign(static_cast<size_t>(out_size) * max_count, 0.f);
        for (int o = 0; o < out_size; ++o) {
            const double center = (o + 0.5) * scale;
            int xmin = static_cast<int>(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = static_cast<int>(center + support + 0.5);
            if (xmax > in_size) xmax = in_size;
            const int n = std::min(xmax - xmin, max_count);
            double total = 0.0;
            float* w = &weight[static_cast<size_t>(o) * max_count];
            for (int k = 0; k < n; ++k) {
                const double t = std::fabs((k + xmin - center + 0.5) / filterscale);
                const double v = t < 1.0 ? 1.0 - t : 0.0;
                w[k] = static_cast<float>(v);
                total += v;
            }
            if (total > 0.0)
                for (int k = 0; k < n; ++k) w[k] = static_cast<float>(w[k] / total);
            first[o] = xmin;
            count[o] = n;
        }
    }
};

// Write one region's network input (3 x size x size floats, planar) from an
// 8-bit BGR image with rows `step` bytes apart: resized to size x size with
// Pillow's bilinear filter (regions of the input size are copied 1:1), then
// normalized.
inline void fill_region_input(const uint8_t* bgr, size_t step, const RegionXform& t, int size,
                              const InputNorm& norm, float* dst) {
    const size_t plane = static_cast<size_t>(size) * size;
    // Source channel (in BGR memory order) for each network channel
    int src_ch[3];
    for (int c = 0; c < 3; ++c) src_ch[c] = norm.bgr ? c : 2 - c;
    float inv_std[3];
    for (int c = 0; c < 3; ++c) inv_std[c] = 1.0f / norm.std[c];

    if (t.rw == size && t.rh == size) {
        for (int y = 0; y < size; ++y) {
            const uint8_t* row = bgr + static_cast<size_t>(t.ry + y) * step + static_cast<size_t>(t.rx) * 3;
            for (int c = 0; c < 3; ++c) {
                float* out = dst + c * plane + static_cast<size_t>(y) * size;
                const int sc = src_ch[c];
                const float m = norm.mean[c], is = inv_std[c];
                for (int x = 0; x < size; ++x) out[x] = (row[x * 3 + sc] - m) * is;
            }
        }
        return;
    }

    // Pillow: separable resample, horizontal pass into an 8-bit-rounded float
    // buffer, then vertical (Pillow skips a pass whose size doesn't change; the
    // weights of an unchanged axis are the identity, so the result is the same).
    const ResampleAxis ax(t.rw, size), ay(t.rh, size);
    // Only the source rows the vertical pass reads
    const int y_lo = ay.first.front();
    const int y_hi = ay.first.back() + ay.count.back();
    std::vector<float> tmp(static_cast<size_t>(y_hi - y_lo) * size * 3);
    for (int y = y_lo; y < y_hi; ++y) {
        const uint8_t* row = bgr + static_cast<size_t>(t.ry + y) * step + static_cast<size_t>(t.rx) * 3;
        float* out = &tmp[static_cast<size_t>(y - y_lo) * size * 3];
        for (int x = 0; x < size; ++x) {
            const float* w = &ax.weight[static_cast<size_t>(x) * ax.max_count];
            const uint8_t* p = row + static_cast<size_t>(ax.first[x]) * 3;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f;
            for (int k = 0; k < ax.count[x]; ++k) {
                s0 += w[k] * p[k * 3 + 0];
                s1 += w[k] * p[k * 3 + 1];
                s2 += w[k] * p[k * 3 + 2];
            }
            // Pillow stores each pass as 8-bit: round and clamp
            out[x * 3 + 0] = to_u8(s0); out[x * 3 + 1] = to_u8(s1); out[x * 3 + 2] = to_u8(s2);
        }
    }
    for (int y = 0; y < size; ++y) {
        const float* w = &ay.weight[static_cast<size_t>(y) * ay.max_count];
        const int y0 = ay.first[y] - y_lo, n = ay.count[y];
        for (int x = 0; x < size; ++x) {
            float s[3] = {0.f, 0.f, 0.f};
            for (int k = 0; k < n; ++k) {
                const float* p = &tmp[(static_cast<size_t>(y0 + k) * size + x) * 3];
                s[0] += w[k] * p[0]; s[1] += w[k] * p[1]; s[2] += w[k] * p[2];
            }
            for (int c = 0; c < 3; ++c) {
                const size_t o = c * plane + static_cast<size_t>(y) * size + x;
                dst[o] = (to_u8(s[src_ch[c]]) - norm.mean[c]) * inv_std[c];
            }
        }
    }
}

// One detection candidate in network-input pixels.
struct Candidate {
    float score;
    float x1, y1, x2, y2;
    int cls;
};

// TinyFormer / DEIM decode of one region, as LibreYOLO does it: sigmoid of the
// class logits (Q queries x C classes), the top max_det (query, class) pairs
// over all of them (a query can appear with several classes), kept if the
// score is above conf. Boxes are cx, cy, w, h normalized to 0..1 and come back
// as x1, y1, x2, y2 in input pixels (size x size). No NMS: the decoder already
// predicts one box per object. Output is sorted by score, highest first.
inline void decode_detr(const float* logits, const float* boxes, int Q, int C, int size, float conf,
                        int max_det, std::vector<Candidate>& cands) {
    // sigmoid is monotonic: select on logits, threshold on the logit of conf
    const float logit_conf = conf <= 0.f ? -INFINITY : conf >= 1.f ? INFINITY : std::log(conf / (1.f - conf));
    struct Item { float logit; int idx; };
    std::vector<Item> items;
    items.reserve(256);
    const int n = Q * C;
    for (int i = 0; i < n; ++i)
        if (logits[i] > logit_conf) items.push_back({logits[i], i});
    const size_t k = std::min<size_t>(items.size(), static_cast<size_t>(std::max(0, max_det)));
    // Same order as torch.topk on ties: lower flat index first
    auto better = [](const Item& a, const Item& b) { return a.logit > b.logit || (a.logit == b.logit && a.idx < b.idx); };
    std::partial_sort(items.begin(), items.begin() + k, items.end(), better);
    const float lim = static_cast<float>(size);
    auto clampf = [lim](float v) { return v < 0.f ? 0.f : (v > lim ? lim : v); };
    for (size_t j = 0; j < k; ++j) {
        const int q = items[j].idx / C, c = items[j].idx % C;
        const float* b = boxes + static_cast<size_t>(q) * 4;
        const float cx = b[0] * lim, cy = b[1] * lim, hw = 0.5f * b[2] * lim, hh = 0.5f * b[3] * lim;
        const float score = 1.f / (1.f + std::exp(-items[j].logit));
        if (!(score > conf)) continue;  // rounding at the threshold
        cands.push_back({score, clampf(cx - hw), clampf(cy - hh), clampf(cx + hw), clampf(cy + hh), c});
    }
}
