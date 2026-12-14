
#pragma once

#include "scheduler.hpp"

#include <cstdint>

namespace edgeshift {

using ClassId = std::uint8_t;
using RequestId = std::uint32_t;

struct ModelOutput {
    ClassId predicted_class;
    float confidence;
    TimeUs latency_us;
    bool valid;
};

struct WorkloadRecord {
    RequestId request_id;

    TimeUs arrival_time_us;
    TimeUs deadline_us;

    // Ground truth is used only by the evaluator.
    ClassId true_class;

    ModelOutput fast;
    ModelOutput neural;
};

enum class Policy {
    FastOnly,
    NeuralOnly,
    ConfidenceOnly,
    EdgeShift
};

struct RequestOutcome {
    RequestId request_id;
    Policy policy;

    bool produced_prediction;
    ClassId predicted_class;
    TimeUs completion_time_us;
};

RequestOutcome run_request(
    const WorkloadRecord& request,
    Policy policy,
    float confidence_threshold,
    TimeUs safety_margin_us
);

} // namespace edgeshift