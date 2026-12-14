
#include "evaluator.hpp"

#include <cassert>
#include <iostream>

int main()
{
    using namespace edgeshift;

    const WorkloadRecord request{
        .request_id = 42,
        .arrival_time_us = 0,
        .deadline_us = 80'000,
        .true_class = 2,
        .fast = {
            .predicted_class = 1,
            .confidence = 0.61f,
            .latency_us = 15'000,
            .valid = true
        },
        .neural = {
            .predicted_class = 2,
            .confidence = 0.93f,
            .latency_us = 35'000,
            .valid = true
        }
    };

    // Test 1: Correct and on time.
    const RequestOutcome base{
        .request_id = 42,
        .policy = Policy::EdgeShift,
        .produced_prediction = true,
        .predicted_class = 2,
        .completion_time_us = 50'000
    };

    const auto result1 = evaluate_request(request, base);
    assert(result1.correct);
    assert(result1.on_time);
    assert(result1.timely_correct);

    // Test 2: Wrong prediction.
    auto wrong = base;
    wrong.predicted_class = 1;

    const auto result2 = evaluate_request(request, wrong);
    assert(!result2.correct);
    assert(result2.on_time);
    assert(!result2.timely_correct);

    // Test 3: Correct but late.
    auto late = base;
    late.completion_time_us = 90'000;

    const auto result3 = evaluate_request(request, late);
    assert(result3.correct);
    assert(!result3.on_time);
    assert(!result3.timely_correct);

    // Test 4: No prediction.
    auto missing = base;
    missing.produced_prediction = false;

    const auto result4 = evaluate_request(request, missing);
    assert(!result4.correct);
    assert(!result4.on_time);
    assert(!result4.timely_correct);

    std::cout << "All evaluator tests passed!\n";
}
