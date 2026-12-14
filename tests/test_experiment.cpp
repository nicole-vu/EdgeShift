
#include "experiment.hpp"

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

    const auto fast = run_request(request, Policy::FastOnly, 0.80f, 10'000);

    assert(fast.produced_prediction);
    assert(fast.predicted_class == 1);
    assert(fast.completion_time_us == 15'000);

    const auto neural = run_request(request, Policy::NeuralOnly, 0.80f, 10'000);

    assert(neural.produced_prediction);
    assert(neural.predicted_class == 2);
    assert(neural.completion_time_us == 35'000);

    const auto confidence = run_request(request, Policy::ConfidenceOnly, 0.80f, 10'000);

    assert(confidence.produced_prediction);
    assert(confidence.predicted_class == 2);
    assert(confidence.completion_time_us == 50'000);

    const auto adaptive = run_request(request, Policy::EdgeShift, 0.80f, 10'000);

    assert(adaptive.produced_prediction);
    assert(adaptive.predicted_class == 2);
    assert(adaptive.completion_time_us == 50'000);

    std::cout << "All experiment tests passed!\n";
}
