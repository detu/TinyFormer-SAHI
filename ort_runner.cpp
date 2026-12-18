// ONNX Runtime engine: the WebGPU execution provider (a plugin library; Dawn on
// Vulkan under Linux, D3D12 on Windows), or the CPU. The model runs as it is
// exported, in fp32, on either.

#include "runner.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <unordered_map>

#include <onnxruntime_cxx_api.h>

namespace fs = std::filesystem;

namespace {

const char* kWebGpuEp = "WebGpuExecutionProvider";

Ort::Env& ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "tinyformer_sahi");
    return env;
}

std::string shape_str(const std::vector<int64_t>& s) {
    std::string r;
    for (int64_t v : s) r += (r.empty() ? "" : ",") + std::to_string(v);
    return "[" + r + "]";
}

// The WebGPU plugin: --webgpu-plugin, else next to libonnxruntime.so, else the
// build's copy, else next to this program.
std::string find_webgpu_plugin(const std::string& requested) {
    if (!requested.empty()) return requested;
    const char* name = "libonnxruntime_providers_webgpu.so";
    std::error_code ec;
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&OrtGetApiBase), &info) && info.dli_fname) {
        const fs::path p = fs::path(info.dli_fname).parent_path() / name;
        if (fs::is_regular_file(p, ec)) return p.string();
    }
#ifdef TINYFORMER_WEBGPU_PLUGIN
    if (fs::is_regular_file(TINYFORMER_WEBGPU_PLUGIN, ec)) return TINYFORMER_WEBGPU_PLUGIN;
#endif
    const fs::path here = fs::read_symlink("/proc/self/exe", ec).parent_path() / name;
    if (!ec && fs::is_regular_file(here, ec)) return here.string();
    return "";
}

// Register the WebGPU plugin once and return its devices (GPUs Dawn can use).
std::vector<Ort::ConstEpDevice> webgpu_devices(const std::string& plugin_request, std::string& note) {
    static bool registered = false;
    static std::string reg_error;
    if (!registered && reg_error.empty()) {
        const std::string plugin = find_webgpu_plugin(plugin_request);
        if (plugin.empty()) {
            reg_error = "WebGPU plugin libonnxruntime_providers_webgpu.so not found (pass --webgpu-plugin)";
        } else {
            try {
                ort_env().RegisterExecutionProviderLibrary("webgpu", plugin);
                registered = true;
            } catch (const Ort::Exception& e) {
                reg_error = "cannot load the WebGPU plugin " + plugin + ": " + e.what();
            }
        }
    }
    std::vector<Ort::ConstEpDevice> devs;
    if (!registered) {
        note = reg_error;
        return devs;
    }
    for (const Ort::ConstEpDevice& d : ort_env().GetEpDevices())
        if (std::string(d.EpName()) == kWebGpuEp) devs.push_back(d);
    if (devs.empty())
        note = "no GPU for WebGPU (on Linux: is the Vulkan loader libvulkan.so.1 and a GPU driver installed?)";
    return devs;
}

class OrtRunner : public Runner {
public:
    std::unique_ptr<Ort::Session> session;
    std::string in_name, logits_name, boxes_name;
    std::vector<float> in_buf;
    std::vector<int64_t> in_shape;
    std::vector<Ort::Value> outs;
    int logits_idx = 0, boxes_idx = 1;

    float* input() override { return in_buf.data(); }

    bool run(std::string& error) override {
        try {
            Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value in = Ort::Value::CreateTensor<float>(mem, in_buf.data(), in_buf.size(), in_shape.data(),
                                                            in_shape.size());
            const char* in_names[] = {in_name.c_str()};
            const char* out_names[] = {logits_name.c_str(), boxes_name.c_str()};
            outs = session->Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 2);
        } catch (const Ort::Exception& e) {
            error = e.what();
            return false;
        }
        return true;
    }

    std::vector<int64_t> logits_shape() const override { return outs[0].GetTensorTypeAndShapeInfo().GetShape(); }
    std::vector<int64_t> boxes_shape() const override { return outs[1].GetTensorTypeAndShapeInfo().GetShape(); }
    const float* logits() const override { return outs[0].GetTensorData<float>(); }
    const float* boxes() const override { return outs[1].GetTensorData<float>(); }
};

// One session on the WebGPU device (dev != nullptr) or the CPU.
std::unique_ptr<Ort::Session> make_session(const EngineConfig& cfg, const Ort::ConstEpDevice* dev) {
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(std::max(1, cfg.threads));
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (dev) {
        // The WebGPU EP takes one device; Dawn picks the adapter (the GPU Dawn prefers)
        so.AppendExecutionProvider_V2(ort_env(), {*dev}, std::unordered_map<std::string, std::string>{});
    }
    return std::unique_ptr<Ort::Session>(new Ort::Session(ort_env(), cfg.model_path.c_str(), so));
}

}  // namespace

const char* engine_name() {
    static const std::string name = "ONNX Runtime " + Ort::GetVersionString();
    return name.c_str();
}

std::vector<std::string> available_backends() { return {"webgpu", "cpu"}; }

std::unique_ptr<Runner> create_runner(const EngineConfig& cfg, RunnerInfo& info, std::string& error) {
    std::unique_ptr<OrtRunner> m(new OrtRunner);

    // Backend: WebGPU (requested, or first choice for "auto"), else CPU
    try {
        if (cfg.backend == "webgpu" || cfg.backend == "auto") {
            std::string note;
            std::vector<Ort::ConstEpDevice> devs = webgpu_devices(cfg.webgpu_plugin, note);
            if (!devs.empty()) {
                try {
                    m->session = make_session(cfg, &devs[0]);
                    Ort::ConstHardwareDevice hw = devs[0].Device();
                    std::string vendor = hw.Vendor() ? hw.Vendor() : "";
                    if (vendor.empty()) {
                        switch (hw.VendorId()) {
                            case 0x1002: vendor = "AMD"; break;
                            case 0x10de: vendor = "NVIDIA"; break;
                            case 0x8086: vendor = "Intel"; break;
                            default: {
                                char id[16];
                                std::snprintf(id, sizeof id, "0x%04x", hw.VendorId());
                                vendor = id;
                            }
                        }
                    }
                    info.backend = "WebGPU (" + vendor + " GPU, " +
#ifdef _WIN32
                                   "D3D12)";
#else
                                   "Vulkan)";
#endif
                } catch (const Ort::Exception& e) {
                    note = std::string("WebGPU session failed: ") + e.what();
                }
            }
            if (!m->session) {
                if (cfg.backend == "webgpu") {
                    error = note;
                    return nullptr;
                }
                std::cerr << "Note: " << note << "; running on the CPU\n";
            }
        }
        if (!m->session) {
            m->session = make_session(cfg, nullptr);
            info.backend = "CPU (" + std::to_string(std::max(1, cfg.threads)) + " threads)";
        }
    } catch (const Ort::Exception& e) {
        error = std::string("ONNX Runtime cannot load ") + cfg.model_path + ": " + e.what();
        return nullptr;
    }

    Ort::Session& s = *m->session;
    Ort::AllocatorWithDefaultOptions alloc;

    // Input: --in, else the only input
    if (s.GetInputCount() < 1) {
        error = "the model has no input";
        return nullptr;
    }
    size_t in_idx = 0;
    if (!cfg.in_name.empty()) {
        bool found = false;
        for (size_t i = 0; i < s.GetInputCount(); ++i)
            if (s.GetInputNameAllocated(i, alloc).get() == cfg.in_name) in_idx = i, found = true;
        if (!found) {
            error = "input '" + cfg.in_name + "' not found";
            return nullptr;
        }
    }
    m->in_name = s.GetInputNameAllocated(in_idx, alloc).get();
    std::vector<int64_t> in_dims = s.GetInputTypeInfo(in_idx).GetTensorTypeAndShapeInfo().GetShape();
    if (in_dims.size() != 4) {
        error = "input '" + m->in_name + "' has shape " + shape_str(in_dims) + "; expected [batch, 3, H, W]";
        return nullptr;
    }

    // Outputs: --logits/--boxes, else LibreYOLO's names, else the boxes are the output whose last dim is 4
    std::vector<std::string> out_names;
    std::vector<std::vector<int64_t>> out_dims;
    for (size_t i = 0; i < s.GetOutputCount(); ++i) {
        out_names.push_back(s.GetOutputNameAllocated(i, alloc).get());
        out_dims.push_back(s.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
    }
    auto has = [&](const std::string& n) { return std::find(out_names.begin(), out_names.end(), n) != out_names.end(); };
    std::string ln = cfg.logits_name, bn = cfg.boxes_name;
    if (ln.empty() && has("pred_logits")) ln = "pred_logits";
    if (bn.empty() && has("pred_boxes")) bn = "pred_boxes";
    if (ln.empty() || bn.empty()) {
        if (out_names.size() != 2) {
            error = "the model has " + std::to_string(out_names.size()) + " outputs; expected two, class logits "
                    "(batch, queries, classes) and boxes (batch, queries, 4). Pass their names with --logits and --boxes.";
            return nullptr;
        }
        for (size_t i = 0; i < 2; ++i)
            if (bn.empty() && !out_dims[i].empty() && out_dims[i].back() == 4 && out_names[i] != ln) bn = out_names[i];
        for (size_t i = 0; i < 2; ++i)
            if (ln.empty() && out_names[i] != bn) ln = out_names[i];
        if (ln.empty() || bn.empty() || ln == bn) {
            error = "cannot tell the class logits from the boxes output; pass --logits and --boxes";
            return nullptr;
        }
    }
    for (const std::string& n : {ln, bn}) {
        if (!has(n)) {
            std::string all;
            for (const auto& o : out_names) all += (all.empty() ? "" : ", ") + o;
            error = "output '" + n + "' not found (outputs: " + all + ")";
            return nullptr;
        }
    }
    m->logits_name = info.logits_name = ln;
    m->boxes_name = info.boxes_name = bn;
    info.in_name = m->in_name;

    // Batch: the model's own if static (LibreYOLO's static export: 1), else --batch
    info.batch = in_dims[0] > 0 ? static_cast<int>(in_dims[0]) : std::max(1, cfg.batch);
    m->in_shape = {info.batch, 3, cfg.size, cfg.size};
    m->in_buf.assign(static_cast<size_t>(info.batch) * 3 * cfg.size * cfg.size, 0.0f);
    return m;
}
