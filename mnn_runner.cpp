// MNN engine: CUDA, Vulkan or CPU backend.

#include "runner.hpp"

#include <algorithm>
#include <iostream>
#include <map>

#include <MNN/Interpreter.hpp>
#include <MNN/MNNForwardType.h>
#include <MNN/Tensor.hpp>

namespace {

const char* forward_name(int t) {
    switch (t) {
        case MNN_FORWARD_CPU:
        case MNN_FORWARD_CPU_EXTENSION: return "CPU";
        case MNN_FORWARD_CUDA: return "CUDA";
        case MNN_FORWARD_VULKAN: return "Vulkan";
        default: return "other";
    }
}

std::string shape_str(const std::vector<int>& s) {
    std::string r;
    for (int v : s) r += (r.empty() ? "" : ",") + std::to_string(v);
    return "[" + r + "]";
}

class MnnRunner : public Runner {
public:
    std::shared_ptr<MNN::Interpreter> net;
    MNN::Session* session = nullptr;
    // Optional decoder stage: a second model on the CPU (fp32) fed with the
    // first model's outputs, matched by name
    std::shared_ptr<MNN::Interpreter> dec_net;
    MNN::Session* dec_session = nullptr;
    struct Link { MNN::Tensor* from; MNN::Tensor* to; std::unique_ptr<MNN::Tensor> host; };
    std::vector<Link> links;
    MNN::Tensor* in = nullptr;
    MNN::Tensor* out_logits = nullptr;
    MNN::Tensor* out_boxes = nullptr;
    std::unique_ptr<MNN::Tensor> host_in, host_logits, host_boxes;
    std::string logits_name, boxes_name;
    EngineConfig cfg;

    ~MnnRunner() override {
        if (dec_net && dec_session) dec_net->releaseSession(dec_session);
        if (net && session) net->releaseSession(session);
    }

    // The interpreter/session whose outputs are the detections
    MNN::Interpreter* out_net() const { return dec_net ? dec_net.get() : net.get(); }
    MNN::Session* out_session() const { return dec_net ? dec_session : session; }

    // Shape the session for `batch` regions; false if the model can't take it
    // (error stays empty) or on a hard error (error set).
    bool resize(int batch, std::string& error) {
        net->resizeTensor(in, {batch, 3, cfg.size, cfg.size});
        net->resizeSession(session);
        if (dec_net) {
            links.clear();
            for (const auto& kv : dec_net->getSessionInputAll(dec_session)) {
                MNN::Tensor* from = net->getSessionOutput(session, kv.first.c_str());
                if (!from) {
                    error = "the decoder's input '" + kv.first + "' is not an output of the first model";
                    return false;
                }
                dec_net->resizeTensor(kv.second, from->shape());
                links.push_back({from, kv.second, nullptr});
            }
            dec_net->resizeSession(dec_session);
            for (Link& l : links) l.host.reset(new MNN::Tensor(l.from, MNN::Tensor::CAFFE));
        }
        out_logits = out_net()->getSessionOutput(out_session(), logits_name.c_str());
        out_boxes = out_net()->getSessionOutput(out_session(), boxes_name.c_str());
        if (!out_logits || !out_boxes) {
            error = "outputs '" + logits_name + "' / '" + boxes_name + "' not found";
            return false;
        }
        const std::vector<int> l = out_logits->shape(), b = out_boxes->shape();
        if (l.size() != 3 || b.size() != 3 || l[0] != batch || b[0] != batch || b[2] != 4 || l[1] != b[1]) {
            if (batch == 1)
                error = "outputs have shapes " + logits_name + " " + shape_str(l) + " and " + boxes_name + " " +
                        shape_str(b) + "; expected [batch, queries, classes] and [batch, queries, 4]";
            return false;
        }
        host_in.reset(new MNN::Tensor(in, MNN::Tensor::CAFFE));
        host_logits.reset(new MNN::Tensor(out_logits, MNN::Tensor::CAFFE));
        host_boxes.reset(new MNN::Tensor(out_boxes, MNN::Tensor::CAFFE));
        return true;
    }

    float* input() override { return host_in->host<float>(); }

    bool run(std::string& error) override {
        if (!in->copyFromHostTensor(host_in.get())) {
            error = "copy to the backend failed";
            return false;
        }
        const MNN::ErrorCode rc = net->runSession(session);
        if (rc != MNN::NO_ERROR) {
            error = "runSession failed (MNN error " + std::to_string(static_cast<int>(rc)) + ")";
            return false;
        }
        if (dec_net) {
            for (Link& l : links) {
                if (!l.from->copyToHostTensor(l.host.get()) || !l.to->copyFromHostTensor(l.host.get())) {
                    error = "passing features to the decoder failed";
                    return false;
                }
            }
            const MNN::ErrorCode rc2 = dec_net->runSession(dec_session);
            if (rc2 != MNN::NO_ERROR) {
                error = "decoder runSession failed (MNN error " + std::to_string(static_cast<int>(rc2)) + ")";
                return false;
            }
        }
        if (!out_logits->copyToHostTensor(host_logits.get()) || !out_boxes->copyToHostTensor(host_boxes.get())) {
            error = "copy from the backend failed";
            return false;
        }
        return true;
    }

    static std::vector<int64_t> shape64(const MNN::Tensor* t) {
        const std::vector<int> s = t->shape();
        return std::vector<int64_t>(s.begin(), s.end());
    }
    std::vector<int64_t> logits_shape() const override { return shape64(out_logits); }
    std::vector<int64_t> boxes_shape() const override { return shape64(out_boxes); }
    const float* logits() const override { return host_logits->host<float>(); }
    const float* boxes() const override { return host_boxes->host<float>(); }
};

}  // namespace

const char* engine_name() { return "MNN"; }

std::vector<std::string> available_backends() {
    std::vector<std::string> b;
#if TINYFORMER_WITH_CUDA
    b.push_back("cuda");
#endif
#if TINYFORMER_WITH_VULKAN
    b.push_back("vulkan");
#endif
    b.push_back("cpu");
    return b;
}

std::unique_ptr<Runner> create_runner(const EngineConfig& cfg, RunnerInfo& info, std::string& error) {
    std::unique_ptr<MnnRunner> m(new MnnRunner);
    m->cfg = cfg;
    m->net.reset(MNN::Interpreter::createFromFile(cfg.model_path.c_str()), MNN::Interpreter::destroy);
    if (!m->net) {
        error = "MNN cannot load " + cfg.model_path;
        return nullptr;
    }
    m->net->setSessionMode(MNN::Interpreter::Session_Release);

    // Backend: the requested one, or the first compiled GPU backend for "auto"
    std::vector<std::string> order;
    if (cfg.backend == "auto") order = available_backends();
    else order = {cfg.backend};
    for (const std::string& b : order) {
        MNN::ScheduleConfig sc;
        sc.type = b == "cuda" ? MNN_FORWARD_CUDA : b == "vulkan" ? MNN_FORWARD_VULKAN : MNN_FORWARD_CPU;
        sc.backupType = MNN_FORWARD_CPU;  // ops a GPU backend lacks run on the CPU
        if (sc.type == MNN_FORWARD_CPU) sc.numThread = std::max(1, cfg.threads);
        MNN::BackendConfig bc;
        bc.precision = cfg.precision == "high" ? MNN::BackendConfig::Precision_High
                     : cfg.precision == "low" ? MNN::BackendConfig::Precision_Low
                                              : MNN::BackendConfig::Precision_Normal;
        sc.backendConfig = &bc;
        MNN::Session* s = m->net->createSession(sc);
        if (!s) continue;
        int used[4] = {MNN_FORWARD_CPU, MNN_FORWARD_CPU, MNN_FORWARD_CPU, MNN_FORWARD_CPU};
        m->net->getSessionInfo(s, MNN::Interpreter::BACKENDS, used);
        if (used[0] == MNN_FORWARD_CPU_EXTENSION) used[0] = MNN_FORWARD_CPU;  // x86/ARM CPU backend
        if (used[0] != sc.type) {
            // MNN fell back to the CPU: the backend isn't available on this machine
            if (cfg.backend != "auto") {
                std::cerr << "Warning: " << b << " backend not available here; MNN uses "
                          << forward_name(used[0]) << "\n";
            } else if (sc.type != MNN_FORWARD_CPU) {
                m->net->releaseSession(s);
                continue;
            }
        }
        m->session = s;
        info.backend = forward_name(used[0]);
        if (used[0] == MNN_FORWARD_CPU) info.backend += " (" + std::to_string(std::max(1, cfg.threads)) + " threads)";
        break;
    }
    if (!m->session) {
        error = "MNN could not create a session";
        return nullptr;
    }

    if (!cfg.decoder_path.empty()) {
        m->dec_net.reset(MNN::Interpreter::createFromFile(cfg.decoder_path.c_str()), MNN::Interpreter::destroy);
        if (!m->dec_net) {
            error = "MNN cannot load " + cfg.decoder_path;
            return nullptr;
        }
        m->dec_net->setSessionMode(MNN::Interpreter::Session_Release);
        MNN::ScheduleConfig sc;
        sc.type = MNN_FORWARD_CPU;
        sc.numThread = std::max(1, cfg.threads);
        MNN::BackendConfig bc;
        bc.precision = MNN::BackendConfig::Precision_High;  // fp32, also on CPUs with fp16 arithmetic
        sc.backendConfig = &bc;
        m->dec_session = m->dec_net->createSession(sc);
        if (!m->dec_session) {
            error = "MNN could not create a session for the decoder";
            return nullptr;
        }
        info.split = true;
    }

    m->in = cfg.in_name.empty() ? m->net->getSessionInput(m->session, nullptr)
                                : m->net->getSessionInput(m->session, cfg.in_name.c_str());
    if (!m->in) {
        error = "input '" + cfg.in_name + "' not found";
        return nullptr;
    }
    info.in_name = cfg.in_name.empty() ? m->net->getSessionInputAll(m->session).begin()->first : cfg.in_name;

    // The two outputs: by --logits/--boxes, else LibreYOLO's names, else by shape
    // (boxes are the output whose last dimension is 4).
    const std::map<std::string, MNN::Tensor*>& outs = m->out_net()->getSessionOutputAll(m->out_session());
    std::string ln = cfg.logits_name, bn = cfg.boxes_name;
    if (ln.empty() && outs.count("pred_logits")) ln = "pred_logits";
    if (bn.empty() && outs.count("pred_boxes")) bn = "pred_boxes";
    if (ln.empty() || bn.empty()) {
        if (outs.size() != 2) {
            error = "the model has " + std::to_string(outs.size()) + " outputs; expected two, class logits "
                    "(batch, queries, classes) and boxes (batch, queries, 4). Pass their names with --logits "
                    "and --boxes.";
            return nullptr;
        }
        for (const auto& kv : outs) {
            const std::vector<int> s = kv.second->shape();
            const bool is_box = !s.empty() && s.back() == 4;
            if (bn.empty() && is_box && kv.first != ln) bn = kv.first;
        }
        for (const auto& kv : outs)
            if (ln.empty() && kv.first != bn) ln = kv.first;
        if (ln.empty() || bn.empty() || ln == bn) {
            error = "cannot tell the class logits from the boxes output; pass --logits and --boxes";
            return nullptr;
        }
    }
    for (const std::string& n : {ln, bn}) {
        if (!outs.count(n)) {
            std::string all;
            for (const auto& kv : outs) all += (all.empty() ? "" : ", ") + kv.first;
            error = "output '" + n + "' not found (outputs: " + all + ")";
            return nullptr;
        }
    }
    m->logits_name = info.logits_name = ln;
    m->boxes_name = info.boxes_name = bn;

    // Batch: try the requested size; models exported without a dynamic batch stay at 1
    std::string err;
    info.batch = std::max(1, cfg.batch);
    if (!m->resize(info.batch, err)) {
        if (!err.empty()) {
            error = err;
            return nullptr;
        }
        info.batch = 1;
        if (!m->resize(1, err)) {
            error = err;
            return nullptr;
        }
    }
    return m;
}
