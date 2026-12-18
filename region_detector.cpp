// Regions (SAHI slices, the optional full image) are resized on the CPU
// (OpenMP, one region per thread) straight into the engine's input buffer, run
// in batches, and decoded on the CPU; only boxes above the threshold are kept.

#include "region_detector.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// Probe the session: run every batch slot on the same input and check that
// the outputs have the expected shapes and that all slots agree. A model
// traced at batch 1 can accept a larger batch and still compute it wrongly
// (TinyFormer's decoder repeats its anchors per image only when traced with a
// batch above 1); such a model fails here or gives differing slots.
bool probe(Runner& r, const EngineConfig& cfg, int batch, int& Q, int& C, std::string& error) {
    const size_t per = static_cast<size_t>(3) * cfg.size * cfg.size;
    float* in = r.input();
    // A smooth, non-constant pattern, the same in every slot
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < cfg.size; ++y)
            for (int x = 0; x < cfg.size; ++x)
                in[c * static_cast<size_t>(cfg.size) * cfg.size + static_cast<size_t>(y) * cfg.size + x] =
                    std::sin(0.05f * x + 0.03f * y + c) * 1.5f;
    for (int b = 1; b < batch; ++b) std::copy(in, in + per, in + b * per);
    if (!r.run(error)) return false;
    const std::vector<int64_t> l = r.logits_shape(), bx = r.boxes_shape();
    if (l.size() != 3 || bx.size() != 3 || l[0] != batch || bx[0] != batch || bx[2] != 4 || l[1] != bx[1]) {
        error = "unexpected output shapes";
        return false;
    }
    Q = static_cast<int>(l[1]);
    C = static_cast<int>(l[2]);
    // Compare slots without regard to query order (a near-tie can swap queries
    // between slots): per slot, the sorted best logit, cx and cy of all queries.
    const size_t nl = static_cast<size_t>(Q) * C, nb = static_cast<size_t>(Q) * 4;
    const float *lp = r.logits(), *bp = r.boxes();
    auto summary = [&](int b) {
        std::vector<std::vector<float>> v(3, std::vector<float>(Q));
        for (int q = 0; q < Q; ++q) {
            const float* l = lp + b * nl + static_cast<size_t>(q) * C;
            v[0][q] = *std::max_element(l, l + C);
            v[1][q] = bp[b * nb + static_cast<size_t>(q) * 4];
            v[2][q] = bp[b * nb + static_cast<size_t>(q) * 4 + 1];
        }
        for (auto& x : v) std::sort(x.begin(), x.end());
        return v;
    };
    const auto ref = summary(0);
    for (const auto& x : ref)
        for (float f : x)
            if (!std::isfinite(f)) {
                error = "non-finite outputs (on a GPU backend: fp16 overflow; run tools/make_fp16_safe.py on the "
                        ".onnx, or use --backend cpu)";
                return false;
            }
    const float tol[3] = {0.05f, 0.01f, 0.01f};
    for (int b = 1; b < batch; ++b) {
        const auto s = summary(b);
        int bad = 0;
        for (int k = 0; k < 3; ++k)
            for (int q = 0; q < Q; ++q)
                if (!(std::fabs(s[k][q] - ref[k][q]) <= tol[k] * (k == 0 ? 1.f + std::fabs(ref[k][q]) : 1.f))) ++bad;
        if (bad > std::max(3, Q / 20)) {  // a few near-ties at the top-K cut are fine
            error = "batch slots disagree";
            return false;
        }
    }
    return true;
}

}  // namespace

std::unique_ptr<RegionDetector> RegionDetector::create(const EngineConfig& cfg, DetectorInfo& info,
                                                       std::string& error) {
    std::unique_ptr<RegionDetector> d(new RegionDetector);
    d->cfg_ = cfg;
    RunnerInfo ri;
    d->runner_ = create_runner(cfg, ri, error);
    if (!d->runner_) return nullptr;

    int Q = 0, C = 0;
    std::string err;
    if (!probe(*d->runner_, cfg, ri.batch, Q, C, err)) {
        if (ri.batch == 1) {
            error = "test run failed: " + err;
            return nullptr;
        }
        // The batch dimension doesn't work: one region per run
        info.batch_note = "batch " + std::to_string(ri.batch) + " " + (err == "batch slots disagree" ? "gives wrong results" : "fails") +
                          " with this model (" + err + "); export it with --batch 2 --dynamic to run several regions per call";
        d->runner_.reset();
        EngineConfig one = cfg;
        one.batch = 1;
        d->runner_ = create_runner(one, ri, error);
        if (!d->runner_) return nullptr;
        if (!probe(*d->runner_, one, 1, Q, C, err)) {
            error = "test run failed: " + err;
            return nullptr;
        }
    } else if (ri.batch < cfg.batch) {
        info.batch_note = "the model has a fixed batch size";
    }
    if (C < 1 || Q < 1) {
        error = "the model outputs " + std::to_string(Q) + " queries x " + std::to_string(C) + " classes";
        return nullptr;
    }
    info.backend = ri.backend;
    info.in_name = ri.in_name;
    info.logits_name = ri.logits_name;
    info.boxes_name = ri.boxes_name;
    info.batch = ri.batch;
    info.split = ri.split;
    info.n_query = Q;
    info.n_class = C;
    d->info_ = info;
    return d;
}

int RegionDetector::detect(const cv::Mat& bgr, const std::vector<Region>& regions, float conf, int max_det,
                           float nms_iou, std::vector<std::vector<Detection>>& per_region) {
    per_region.assign(regions.size(), {});
    const int S = cfg_.size, B = info_.batch, Q = info_.n_query, C = info_.n_class;
    const size_t in_per = static_cast<size_t>(3) * S * S;
    const size_t logits_per = static_cast<size_t>(Q) * C, boxes_per = static_cast<size_t>(Q) * 4;
    int failed = 0, runs = 0;
    std::vector<RegionXform> xf(B);
    for (size_t start = 0; start < regions.size(); start += B) {
        // Always a full batch: unused slots keep earlier data and are ignored,
        // so the input shape never changes.
        const int n = static_cast<int>(std::min<size_t>(B, regions.size() - start));
        ++runs;
        float* in = runner_->input();

        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < n; ++i) {
            const Region& r = regions[start + i];
            xf[i] = make_xform(r.x, r.y, r.width, r.height, S);
            fill_region_input(bgr.data, bgr.step[0], xf[i], S, cfg_.norm, in + i * in_per);
        }

        std::string err;
        if (!runner_->run(err)) {
            std::cerr << "Inference failed on regions " << start << ".." << (start + n - 1) << ": " << err << "\n";
            failed += n;
            continue;
        }

        const float* lg = runner_->logits();
        const float* bx = runner_->boxes();
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < n; ++i) {
            const RegionXform& t = xf[i];
            std::vector<Candidate> cands;
            decode_detr(lg + i * logits_per, bx + i * boxes_per, Q, C, S, conf, max_det, cands);
            std::vector<Detection> dets;
            dets.reserve(cands.size());
            for (const Candidate& c : cands) {
                // Undo the resize, clamp to the region, then shift to image coordinates
                const float x1 = std::clamp(c.x1 / t.sx, 0.0f, static_cast<float>(t.rw));
                const float y1 = std::clamp(c.y1 / t.sy, 0.0f, static_cast<float>(t.rh));
                const float x2 = std::clamp(c.x2 / t.sx, 0.0f, static_cast<float>(t.rw));
                const float y2 = std::clamp(c.y2 / t.sy, 0.0f, static_cast<float>(t.rh));
                if (x2 - x1 < 1.0f || y2 - y1 < 1.0f) continue;
                dets.push_back({cv::Rect2f(x1 + t.rx, y1 + t.ry, x2 - x1, y2 - y1), c.score, c.cls});
            }
            // TinyFormer is a set predictor (no NMS in LibreYOLO); optional NMS within the region
            per_region[start + i] = nms_iou > 0.f ? apply_class_aware_nms(dets, conf, nms_iou) : std::move(dets);
        }
    }
    last_ = "batch " + std::to_string(B) + ", " + std::to_string(runs) + " run(s)";
    return failed;
}
