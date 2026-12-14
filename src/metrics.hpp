#pragma once

#include "evaluator.hpp"

#include <cstdint>

namespace edgeshift {

struct SummaryMetrics {
    std::uint64_t total_requests = 0;
    std::uint64_t accepted_predictions = 0;
    std::uint64_t correct_predictions = 0;
    std::uint64_t timely_correct_predictions = 0;
    std::uint64_t no_result_requests = 0;

    double timely_correct_rate() const
    {
        if (total_requests == 0)
        {
            return 0.0;
        }

        return static_cast<double>(timely_correct_predictions) / total_requests;
    }

    double accepted_accuracy() const
    {
        if (accepted_predictions == 0)
        {
            return 0.0;
        }

        return static_cast<double>(correct_predictions) / accepted_predictions;
    }
};

void update_metrics(
    SummaryMetrics& metrics,
    const RequestOutcome& outcome,
    const EvaluationResult& evaluation
);

} // namespace edgeshift