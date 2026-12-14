#pragma once

#include "experiment.hpp"
#include "worker.hpp"

#include <cstddef>
#include <vector>

namespace edgeshift {

enum class OperationType {
    Fast,
    Neural
};

struct InferenceOperation {
    std::size_t request_index;
    OperationType type;
    TimeUs ready_time_us;
    TimeUs duration_us;
};

struct OperationTrace {
    RequestId request_id;
    OperationType type;
    TimeUs start_us;
    TimeUs finish_us;
};

struct SimulationResult {
    std::vector<RequestOutcome> outcomes;
    std::vector<OperationTrace> trace;
};

std::vector<OperationTrace> simulate_operations(
    const std::vector<InferenceOperation>& operations
);

SimulationResult simulate_workload(
    const std::vector<WorkloadRecord>& workload,
    Policy policy,
    float confidence_threshold,
    TimeUs estimated_fast_time_us,
    TimeUs estimated_neural_time_us,
    TimeUs safety_margin_us
);

} // namespace edgeshift