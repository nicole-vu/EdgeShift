#pragma once

#include "experiment.hpp"

namespace edgeshift {

struct EvaluationResult {
    bool correct; // the accepted prediction matchs the ground truth
    bool on_time; // the accepted prediction delivered by the deadline
    bool timely_correct; // both correct and on time
};

EvaluationResult evaluate_request(
    const WorkloadRecord& request,
    const RequestOutcome& outcome
);

} // namespace edgeshift
