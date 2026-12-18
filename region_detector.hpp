// Detector on top of an inference engine (runner.hpp): resizes the regions of
// an image to the network input, runs them in batches, decodes and maps the
// boxes back.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "detector.hpp"
#include "runner.hpp"

struct DetectorInfo {
    std::string backend;  // what actually runs, e.g. "CUDA"
    std::string in_name, logits_name, boxes_name;
    int batch = 1;
    bool split = false;  // decoder on the CPU
    std::string batch_note;  // why the batch is smaller than requested, if it is
    int n_query = 0, n_class = 0;
};

class RegionDetector {
public:
    // Opens the model and checks it on a blank input. Returns null and sets
    // error on failure.
    static std::unique_ptr<RegionDetector> create(const EngineConfig& cfg, DetectorInfo& info, std::string& error);

    // Run the model on every region (resized to the input size). per_region[i]
    // gets region i's detections in image coordinates: the top max_det
    // (query, class) pairs above conf, then class-aware NMS within the region
    // if nms_iou > 0. Returns the number of regions that failed.
    int detect(const cv::Mat& bgr, const std::vector<Region>& regions, float conf, int max_det, float nms_iou,
               std::vector<std::vector<Detection>>& per_region);

    std::string last_run_desc() const { return last_; }

private:
    RegionDetector() = default;
    std::unique_ptr<Runner> runner_;
    EngineConfig cfg_;
    DetectorInfo info_;
    std::string last_;
};
