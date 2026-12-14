#include "workload.hpp"
#include "simulator.hpp"
#include "evaluator.hpp"
#include "metrics.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace edgeshift;

struct Scenario {
    std::string name;
    TimeUs arrival_interval_us;
    TimeUs relative_deadline_us;
    ArrivalPattern pattern;
};

/**
 * @brief Evaluates all outcomes from a simulation.
 */
SummaryMetrics evaluate_simulation(
    const std::vector<WorkloadRecord>& workload,
    const SimulationResult& simulation)
{
    if (workload.size() != simulation.outcomes.size())
    {
        throw std::runtime_error("Outcome count mismatch");
    }

    SummaryMetrics metrics{};

    for (std::size_t i = 0; i < workload.size(); ++i)
    {
        const auto evaluation = evaluate_request(workload[i], simulation.outcomes[i]);

        update_metrics(metrics, simulation.outcomes[i], evaluation);
    }

    return metrics;
}

const char* policy_name(Policy policy)
{
    switch (policy)
    {
        case Policy::FastOnly:
            return "FastOnly";
        case Policy::NeuralOnly:
            return "NeuralOnly";
        case Policy::ConfidenceOnly:
            return "ConfidenceOnly";
        case Policy::EdgeShift:
            return "EdgeShift";
    }

    return "Unknown";
}

int main()
{
    constexpr float threshold = 0.80f;
    constexpr TimeUs estimated_fast_us = 13'000;
    constexpr TimeUs margin_us = 5'000;

    constexpr std::array<TimeUs, 3> neural_estimates{
        25'000, 35'000, 45'000
    };

    const std::array<Scenario, 4> scenarios{{
        {"moderate", 25'000, 100'000, ArrivalPattern::Regular},
        {"heavy",    10'000, 100'000, ArrivalPattern::Regular},
        {"tight",    20'000,  45'000, ArrivalPattern::Regular},
        {"bursty",   20'000, 100'000, ArrivalPattern::Bursty}
    }};

    constexpr std::array<std::uint32_t, 20> seeds{
        42, 1337, 2026, 7, 11,
        23, 47, 83, 101, 211,
        307, 401, 503, 601, 701,
        809, 907, 1009, 1103, 1201
    };

    constexpr std::array<Policy, 4> policies{
        Policy::FastOnly,
        Policy::NeuralOnly,
        Policy::ConfidenceOnly,
        Policy::EdgeShift
    };
    
    std::filesystem::create_directories("results");

    std::ofstream csv("results/latency_sensitivity.csv");

    if (!csv)
    {
        throw std::runtime_error("Failed to create CSV");
    }

    csv << "scenario,seed,policy,estimated_neural_us,"
        << "tcr,accepted_accuracy,no_result_rate,"
        << "operations_executed\n";
        
    for (const auto& scenario : scenarios)
    {
        for (const auto seed : seeds)
        {
            const WorkloadConfig config{
                .request_count = 100,
                .random_seed = seed,
                .arrival_interval_us = scenario.arrival_interval_us,
                .relative_deadline_us = scenario.relative_deadline_us,
                .arrival_pattern = scenario.pattern
            };

            // All policies and estimates use identical requests.
            const auto workload = generate_workload(config);

            for (const auto estimate : neural_estimates)
            {
                for (const auto policy : policies)
                {
                    const auto simulation = simulate_workload(workload, policy, threshold,
                        estimated_fast_us, estimate, margin_us);

                    const auto metrics = evaluate_simulation(workload, simulation);

                    const double no_result_rate =
                        metrics.total_requests == 0 ? 0.0 :
                        static_cast<double>(
                            metrics.no_result_requests) /
                            metrics.total_requests;

                    csv << scenario.name << ','
                        << seed << ','
                        << policy_name(policy) << ','
                        << estimate << ','
                        << metrics.timely_correct_rate() << ','
                        << metrics.accepted_accuracy() << ','
                        << no_result_rate << ','
                        << simulation.trace.size() << '\n';
                }
            }
        }
    }

    if (!csv)
    {
        throw std::runtime_error("Failed to write CSV");
    }

    std::cout << "Latency sensitivity experiment complete!\n";
}
