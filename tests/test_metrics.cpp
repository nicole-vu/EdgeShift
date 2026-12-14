
#include "metrics.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

int main()
{
    using namespace edgeshift;

    SummaryMetrics metrics{};

    // Request 1: Correct and on time.
    const RequestOutcome correct_outcome{
        .request_id = 1,
        .policy = Policy::EdgeShift,
        .produced_prediction = true,
        .predicted_class = 2,
        .completion_time_us = 50'000
    };

    const EvaluationResult correct_eval{
        .correct = true,
        .on_time = true,
        .timely_correct = true
    };

    update_metrics(metrics, correct_outcome, correct_eval);

    // Request 2: Wrong but on time.
    auto wrong_outcome = correct_outcome;
    wrong_outcome.request_id = 2;

    const EvaluationResult wrong_eval{
        .correct = false,
        .on_time = true,
        .timely_correct = false
    };

    update_metrics(metrics, wrong_outcome, wrong_eval);

    // Request 3: No accepted prediction.
    auto missing_outcome = correct_outcome;
    missing_outcome.request_id = 3;
    missing_outcome.produced_prediction = false;

    const EvaluationResult missing_eval{
        .correct = false,
        .on_time = false,
        .timely_correct = false
    };

    update_metrics(metrics, missing_outcome, missing_eval);

    // Verify counters.
    assert(metrics.total_requests == 3);
    assert(metrics.accepted_predictions == 2);
    assert(metrics.correct_predictions == 1);
    assert(metrics.timely_correct_predictions == 1);
    assert(metrics.no_result_requests == 1);

    // Verify calculated rates.
    assert(std::abs(metrics.timely_correct_rate() - 1.0 / 3.0) < 1e-9);

    assert(std::abs(metrics.accepted_accuracy() - 0.5) < 1e-9);

    std::cout << "All metrics tests passed!\n";
}