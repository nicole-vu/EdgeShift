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
#include <unordered_map>
#include <vector>

namespace {

using namespace edgeshift;

struct Scenario {
    std::string name;
    TimeUs arrival_interval_us;
    TimeUs relative_deadline_us;
    ArrivalPattern arrival_pattern;
};

/**
 * @brief Converts a policy to a CSV-friendly name.
 */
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

/**
 * @brief Evaluates all request outcomes from one simulation.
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
        const auto& request = workload[i];
        const auto& outcome = simulation.outcomes[i];

        const auto evaluation = evaluate_request(request, outcome);

        update_metrics(metrics, outcome, evaluation);
    }

    return metrics;
}

/**
 * @brief Throws if a validation condition fails.
 */
void require(bool condition, const std::string& message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

/**
 * @brief Converts an operation type to a readable name.
 */
const char* operation_name(OperationType type)
{
    return type == OperationType::Fast ? "Fast" : "Neural";
}

/**
 * @brief Validates outcomes, timing, and aggregate counters.
 */
void validate_simulation(
    const std::vector<WorkloadRecord>& workload,
    const SimulationResult& simulation,
    Policy policy,
    const SummaryMetrics& metrics)
{
    require(simulation.outcomes.size() == workload.size(), "Outcome count mismatch");

    std::unordered_map<RequestId, std::size_t> request_indices;

    for (std::size_t i = 0; i < workload.size(); ++i)
    {
        const auto& request = workload[i];
        const auto& outcome = simulation.outcomes[i];

        require(request_indices.emplace(request.request_id, i).second, "Duplicate request ID");
        require(outcome.request_id == request.request_id, "Outcome request ID mismatch");
        require(outcome.policy == policy, "Outcome policy mismatch");
        require(request.deadline_us >= request.arrival_time_us, "Deadline precedes arrival");
        require(outcome.completion_time_us >= request.arrival_time_us, "Completion precedes arrival");

        if (outcome.produced_prediction)
        {
            require(outcome.completion_time_us <= request.deadline_us, "Accepted prediction missed deadline");
        }

        const auto evaluation = evaluate_request(request, outcome);

        require(evaluation.timely_correct == (evaluation.correct && evaluation.on_time),
                "Inconsistent evaluation flags");
    }

    // The worker must not execute overlapping operations
    TimeUs previous_finish = 0;

    for (const auto& op : simulation.trace)
    {
        require(request_indices.contains(op.request_id), "Trace references unknown request ID");

        const auto& request = workload[request_indices.at(op.request_id)];

        require(op.start_us >= previous_finish, "Worker operations overlap");
        require(op.finish_us >= op.start_us, "Operation has negative duration");
        require(op.start_us >= request.arrival_time_us, "Operation begins before request arrival");

        previous_finish = op.finish_us;
    }  

    // Recompute counters independently from per-request evaluations
    std::size_t accepted = 0;
    std::size_t correct = 0;
    std::size_t timely_correct = 0;
    std::size_t no_result = 0;

    for (std::size_t i = 0; i < workload.size(); ++i)
    {
        const auto& outcome = simulation.outcomes[i];
        const auto evaluation = evaluate_request(workload[i], outcome);

        accepted += outcome.produced_prediction ? 1U : 0U;
        correct += evaluation.correct ? 1U : 0U;
        timely_correct += evaluation.timely_correct ? 1U : 0U;
        no_result += outcome.produced_prediction ? 0U : 1U;
    }
    
    require(metrics.total_requests == workload.size(), "Incorrect total request count");
    require(metrics.accepted_predictions == accepted, "Accepted counter mismatch");
    require(metrics.correct_predictions == correct, "Correct counter mismatch");
    require(metrics.timely_correct_predictions == timely_correct, "Timely-correct counter mismatch");
    require(metrics.no_result_requests == no_result, "No-result counter mismatch");
    require(accepted + no_result == workload.size(), "Request accounting mismatch");
}

/**
 * @brief Writes one CSV row per request.
 */
void export_requests(
    std::ofstream& csv,
    const std::string& scenario,
    std::uint32_t seed,
    Policy policy,
    const std::vector<WorkloadRecord>& workload,
    const SimulationResult& simulation)
{
    // Count executed methods using the operation trace.
    std::unordered_map<RequestId, unsigned> fast_counts;
    std::unordered_map<RequestId, unsigned> neural_counts;

    for (const auto& op : simulation.trace)
    {
        if (op.type == OperationType::Fast)
        {
            ++fast_counts[op.request_id];
        }
        else
        {
            ++neural_counts[op.request_id];
        }
    }

    for (std::size_t i = 0; i < workload.size(); ++i)
    {
        const auto& request = workload[i];
        const auto& outcome = simulation.outcomes[i];
        const auto evaluation = evaluate_request(request, outcome);

        csv << scenario << ','
            << seed << ','
            << policy_name(policy) << ','
            << request.request_id << ','
            << request.arrival_time_us << ','
            << request.deadline_us << ','
            << static_cast<unsigned>(request.true_class) << ','
            << static_cast<int>(outcome.produced_prediction) << ',';

        if (outcome.produced_prediction)
        {
            csv << static_cast<unsigned>(outcome.predicted_class);
        }
        else
        {
            csv << "NA";
        }

        csv << ','
            << outcome.completion_time_us << ','
            << static_cast<int>(evaluation.correct) << ','
            << static_cast<int>(evaluation.on_time) << ','
            << static_cast<int>(evaluation.timely_correct) << ','
            << fast_counts[request.request_id] << ','
            << neural_counts[request.request_id]
            << '\n';
    }        
}

/**
 * @brief Writes executed operations in chronological order.
 */
void export_trace(
    std::ofstream& csv,
    const std::string& scenario,
    std::uint32_t seed,
    Policy policy,
    const SimulationResult& simulation)
{
    for (const auto& op : simulation.trace)
    {
        csv << scenario << ','
            << seed << ','
            << policy_name(policy) << ','
            << op.request_id << ','
            << operation_name(op.type) << ','
            << op.start_us << ','
            << op.finish_us
            << '\n';
    }
}

} // namespace

int main()
{
    using namespace edgeshift;

    constexpr float confidence_threshold = 0.80f;
    constexpr TimeUs estimated_fast_us = 13'000;
    constexpr TimeUs estimated_neural_us = 35'000;
    constexpr TimeUs safety_margin_us = 5'000;

    constexpr std::size_t request_count = 100;

    const std::array<Scenario, 6> scenarios{{
        {"light",    60'000, 150'000, ArrivalPattern::Regular},
        {"moderate", 25'000, 100'000, ArrivalPattern::Regular},
        {"heavy",    10'000, 100'000, ArrivalPattern::Regular},
        {"tight",    20'000,  45'000, ArrivalPattern::Regular},

        // Same arrivals as moderate, but a longer deadline.
        {"relaxed",  25'000, 200'000, ArrivalPattern::Regular},

        // Same average arrival interval as 20 ms regular traffic.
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

    constexpr std::array<float, 5> thresholds{
        0.60f, 0.70f, 0.80f, 0.90f, 0.95f
    };

    std::ofstream csv("results/experiment_results.csv");

    if (!csv)
    {
        throw std::runtime_error("Unable to create experiment_results.csv");
    }

    csv << "scenario,seed,policy,request_count,"
        << "accepted,correct,timely_correct,no_result,"
        << "tcr,accepted_accuracy,no_result_rate,"
        << "operations_executed\n";

    std::ofstream sensitivity_csv("results/threshold_sensitivity.csv");

    if (!sensitivity_csv)
    {
        throw std::runtime_error("Unable to create threshold_sensitivity.csv");
    }

    sensitivity_csv
        << "scenario,seed,threshold,tcr,accepted_accuracy,"
        << "no_result_rate,operations_executed\n";

    std::ofstream request_csv("results/request_results.csv");
    std::ofstream trace_csv("results/operation_trace.csv");

    if (!request_csv || !trace_csv)
    {
        throw std::runtime_error("Unable to create detailed CSV files");
    }

    request_csv
        << "scenario,seed,policy,request_id,arrival_us,deadline_us,"
        << "true_class,produced_prediction,predicted_class,completion_us,"
        << "correct,on_time,timely_correct,fast_executed,neural_executed\n";

    trace_csv
        << "scenario,seed,policy,request_id,operation_type,"
        << "start_us,finish_us\n";

    // Generate one common workload for each scenario and seed.
    for (const auto& scenario : scenarios)
    {
        for (const auto seed : seeds)
        {
            const WorkloadConfig config{
                .request_count = request_count,
                .random_seed = seed,
                .arrival_interval_us = scenario.arrival_interval_us,
                .relative_deadline_us = scenario.relative_deadline_us,
                .arrival_pattern = scenario.arrival_pattern
            };

            const auto workload = generate_workload(config);

            // -------------------------------------------------------------
            // Experiment 1: Compare all four policies at threshold 0.80.
            // -------------------------------------------------------------
            for (const auto policy : policies)
            {
                const auto simulation = simulate_workload(
                    workload,
                    policy,
                    confidence_threshold,
                    estimated_fast_us,
                    estimated_neural_us,
                    safety_margin_us
                );

                const auto metrics = evaluate_simulation(workload, simulation);

                // Validate each simulation before recording its results.
                validate_simulation(workload, simulation, policy, metrics);

                // Save request-level outcomes and operation timings.
                export_requests(request_csv, scenario.name, seed, policy, workload, simulation);

                export_trace(trace_csv, scenario.name, seed, policy, simulation);

                const double no_result_rate = metrics.total_requests == 0 ? 0.0
                    : static_cast<double>(metrics.no_result_requests) / metrics.total_requests;

                csv << scenario.name << ','
                    << seed << ','
                    << policy_name(policy) << ','
                    << metrics.total_requests << ','
                    << metrics.accepted_predictions << ','
                    << metrics.correct_predictions << ','
                    << metrics.timely_correct_predictions << ','
                    << metrics.no_result_requests << ','
                    << metrics.timely_correct_rate() << ','
                    << metrics.accepted_accuracy() << ','
                    << no_result_rate << ','
                    << simulation.trace.size() << '\n';

                std::cout
                    << scenario.name << " | "
                    << seed << " | "
                    << policy_name(policy)
                    << " | TCR: "
                    << metrics.timely_correct_rate()
                    << '\n';
            }
            
            // -------------------------------------------------------------
            // Experiment 2: EdgeShift confidence-threshold sensitivity.
            // -------------------------------------------------------------
            for (const auto threshold : thresholds)
            {
                const auto simulation = simulate_workload(
                    workload,
                    Policy::EdgeShift,
                    threshold,
                    estimated_fast_us,
                    estimated_neural_us,
                    safety_margin_us
                );

                const auto metrics =
                    evaluate_simulation(workload, simulation);

                const double no_result_rate =
                    metrics.total_requests == 0
                        ? 0.0
                        : static_cast<double>(metrics.no_result_requests)
                            / metrics.total_requests;

                sensitivity_csv
                    << scenario.name << ','
                    << seed << ','
                    << threshold << ','
                    << metrics.timely_correct_rate() << ','
                    << metrics.accepted_accuracy() << ','
                    << no_result_rate << ','
                    << simulation.trace.size() << '\n';
            }
        }
    }

    if (!csv)
    {
        throw std::runtime_error("Error writing CSV");
    }

    std::cout
        << "\nResults saved to "
        << "results/experiment_results.csv\n";
}