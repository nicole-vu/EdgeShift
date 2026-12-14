#include "experiment.hpp"
#include "evaluator.hpp"
#include "metrics.hpp"

#include <array>
#include <iomanip>
#include <iostream>

int main()
{
    using namespace edgeshift;

    // Small, synthetic workload for validating the pipeline.
    const std::array<WorkloadRecord, 5> workload{{
        {1, 0, 80'000, 2, {1, 0.61f, 15'000, true},
                           {2, 0.93f, 35'000, true}},
        {2, 0, 40'000, 0, {0, 0.95f, 10'000, true},
                           {0, 0.98f, 35'000, true}},
        {3, 0, 40'000, 1, {2, 0.52f, 15'000, true},
                           {1, 0.91f, 35'000, true}},
        {4, 0, 70'000, 2, {2, 0.85f, 12'000, true},
                           {2, 0.96f, 40'000, true}},
        {5, 0, 45'000, 0, {1, 0.55f, 15'000, true},
                           {0, 0.94f, 30'000, true}}
    }}; 

    const std::array<Policy, 4> policies{
        Policy::FastOnly,
        Policy::NeuralOnly,
        Policy::ConfidenceOnly,
        Policy::EdgeShift
    };

    constexpr float threshold = 0.80f;
    constexpr TimeUs margin_us = 10'000;

    for (const Policy policy : policies)
    {
        SummaryMetrics metrics{};

        for (const auto& request : workload)
        {
            const auto outcome = run_request(request, policy, threshold, margin_us);
            const auto evaluation = evaluate_request(request, outcome);

            update_metrics(metrics, outcome, evaluation);
        }

        std::cout << "Policy: " << static_cast<int>(policy)
                  << "\nRequests: " << metrics.total_requests
                  << "\nTCR: " << std::fixed
                  << std::setprecision(2)
                  << metrics.timely_correct_rate() * 100.0
                  << "%\nAccepted accuracy: "
                  << metrics.accepted_accuracy() * 100.0
                  << "%\n\n";
    }
}