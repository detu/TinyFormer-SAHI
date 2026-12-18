// Inference engine behind the detector: a Runner owns one model session with a
// fixed batch size, a host input buffer and the two host outputs of a
// DETR-style model, class logits and boxes (ONNX Runtime: WebGPU or CPU,
// ort_runner.cpp).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "region_ops.hpp"

struct EngineConfig {
    std::string model_path;            // .onnx
    std::string backend = "auto";      // auto or one of available_backends()
    std::string webgpu_plugin;         // WebGPU plugin library; empty: next to libonnxruntime.so / the program
    int threads = 4;                   // CPU threads
    int batch = 8;                     // regions per run (if the model accepts a batch dimension)
    int size = 640;                    // network input size
    InputNorm norm;
    std::string in_name;               // empty: the model's only input
    std::string logits_name;           // empty: "pred_logits", else the output whose last dim isn't 4
    std::string boxes_name;            // empty: "pred_boxes", else the output whose last dim is 4
};

struct RunnerInfo {
    std::string backend;  // what actually runs, e.g. "WebGPU (Vulkan, AMD ...)", "CPU (8 threads)"
    std::string in_name, logits_name, boxes_name;
    int batch = 1;
};

class Runner {
public:
    virtual ~Runner() = default;
    // Host buffer for batch * 3 * size * size floats (NCHW)
    virtual float* input() = 0;
    virtual bool run(std::string& error) = 0;
    // Valid after a successful run(): (batch, queries, classes) and (batch, queries, 4)
    virtual std::vector<int64_t> logits_shape() const = 0;
    virtual std::vector<int64_t> boxes_shape() const = 0;
    virtual const float* logits() const = 0;
    virtual const float* boxes() const = 0;
};

// Opens the model on the requested backend (falling back as "auto" allows) with
// cfg.batch regions per run, or 1 if the model has a fixed batch of 1.
std::unique_ptr<Runner> create_runner(const EngineConfig& cfg, RunnerInfo& info, std::string& error);

// Backends of the engine in this build, GPU first; always ends with "cpu".
std::vector<std::string> available_backends();

// Name of the inference engine ("ONNX Runtime <version>").
const char* engine_name();
