#include "simulator.hpp"

#include <algorithm>
#include <numeric>

namespace edgeshift {

/**
 * @brief Executes predefined operations on a single shared worker.
 * @param operations Operations with known ready times and durations.
 * @return Execution traces in first-ready, first-served order.
 * @note Ties preserve input order. Does not generate operations dynamically.
 */
std::vector<OperationTrace> simulate_operations(
    const std::vector<InferenceOperation>& operations) 
{
    std::vector<std::size_t> order(operations.size());

    std::iota(order.begin(), order.end(), 0);

    // Sort indices without modifying the original operations.
    std::stable_sort(
        order.begin(), 
        order.end(),
        [&](std::size_t a, std::size_t b) {
            return operations[a].ready_time_us < operations[b].ready_time_us;
        }
    );

    WorkerState worker{};
    std::vector<OperationTrace> trace;
    trace.reserve(operations.size());

    for (const auto index : order)
    {
        const auto& op = operations[index];

        const auto window = schedule_operation(worker, op.ready_time_us,
            op.duration_us);

        trace.push_back(OperationTrace{
            .request_id = static_cast<RequestId>(op.request_index),
            .type = op.type,
            .start_us = window.start_us,
            .finish_us = window.finish_us
        });
    }

    return trace;
}

namespace {

/**
 * @brief Estimates waiting time from queued operations.
 * @note Uses calibrated durations rather than actual runtimes.
 */
TimeUs estimate_queue_delay(
    const std::vector<InferenceOperation>& pending,
    TimeUs now_us,
    TimeUs estimated_fast_time_us,
    TimeUs estimated_neural_time_us)
{
    TimeUs delay_us = 0;

    for (const auto& op : pending)
    {
        if (op.ready_time_us > now_us)
        {
            continue;
        }

        delay_us += op.type == OperationType::Fast
            ? estimated_fast_time_us
            : estimated_neural_time_us;
    }

    return delay_us;
}

} // namespace

/**
 * @brief Simulates inference requests on one shared worker.
 * @param workload Requests with predictions and execution times.
 * @param policy Inference selection policy.
 * @param confidence_threshold Minimum confidence for accepting A.
 * @param estimated_fast_time_us Estimated execution time of A.
 * @param estimated_neural_time_us Estimated execution time of B.
 * @param safety_margin_us Additional deadline safety margin.
 * @return Request outcomes and execution traces.
 * @note EdgeShift estimates queue delay from currently ready operations.
 */
SimulationResult simulate_workload(
    const std::vector<WorkloadRecord>& workload,
    Policy policy,
    float confidence_threshold,
    TimeUs estimated_fast_time_us,
    TimeUs estimated_neural_time_us,
    TimeUs safety_margin_us)
{
    SimulationResult result{};

    result.outcomes.resize(workload.size());

    std::vector<InferenceOperation> pending;
    pending.reserve(workload.size() * 2);

    // Queue the first operation for each request.
    for (std::size_t i = 0; i < workload.size(); i++)
    {
        const auto& request = workload[i];

        result.outcomes[i] = RequestOutcome{
            .request_id = request.request_id,
            .policy = policy,
            .produced_prediction = false,
            .predicted_class = 0,
            .completion_time_us = request.arrival_time_us
        };

        const bool neural_first = (policy == Policy::NeuralOnly);

        pending.push_back(InferenceOperation{
            .request_index = i,
            .type = neural_first ? OperationType::Neural : OperationType::Fast,
            .ready_time_us = request.arrival_time_us,
            .duration_us = neural_first ? request.neural.latency_us : request.fast.latency_us
        });
    }

    WorkerState worker{};

    while (!pending.empty())
    {
        // Select the earliest-ready operation.
        const auto next = std::min_element(
            pending.begin(), 
            pending.end(),
            [](const auto& a, const auto& b) {
                return a.ready_time_us < b.ready_time_us;
            });

        const InferenceOperation op = *next;
        pending.erase(next);

        const auto& request = workload[op.request_index];
        auto& outcome = result.outcomes[op.request_index];

        // Find when the worker could start this operation.
        const TimeUs earliest_start = std::max(op.ready_time_us, worker.available_at_us);

        // Skip positive duration operations that can't start before the request's deadline
        if (earliest_start >= request.deadline_us)
        {
            outcome.completion_time_us = earliest_start;
            continue;
        }

        const auto window = schedule_operation(worker, op.ready_time_us, op.duration_us);

        result.trace.push_back(OperationTrace{
            .request_id = request.request_id,
            .type = op.type,
            .start_us = window.start_us,
            .finish_us = window.finish_us
        });

        // Handle completed neural inference.
        if (op.type == OperationType::Neural)
        {
            outcome.completion_time_us = window.finish_us;

            if (request.neural.valid && window.finish_us <= request.deadline_us)
            {
                outcome.produced_prediction = true;
                outcome.predicted_class = request.neural.predicted_class;
            }

            continue;
        }

        // Handle completed fast inference.
        outcome.completion_time_us = window.finish_us;

        if (!request.fast.valid || window.finish_us > request.deadline_us)
        {
            continue;
        }

        if (policy == Policy::FastOnly || request.fast.confidence >= confidence_threshold)
        {
            outcome.produced_prediction = true;
            outcome.predicted_class = request.fast.predicted_class; 
            continue;
        }

        bool run_neural = (policy == Policy::ConfidenceOnly);

        if (policy == Policy::EdgeShift)
        {
            const TimeUs estimated_wait_us = estimate_queue_delay(
                pending,
                window.finish_us,
                estimated_fast_time_us,
                estimated_neural_time_us
            );

            const DecisionInput input{
                .fast_result_valid = request.fast.valid,
                .confidence = request.fast.confidence,
                .confidence_threshold = confidence_threshold,
                .now_us = window.finish_us,
                .deadline_us = request.deadline_us,
                .estimated_neural_time_us = estimated_wait_us + estimated_neural_time_us,
                .safety_margin_us = safety_margin_us
            };
            
            run_neural = decide_after_fast(input) == Decision::RunNeural;
        }

        // Queue B only after A has completed.
        if (run_neural)
        {
            pending.push_back(InferenceOperation{
                .request_index = op.request_index,
                .type = OperationType::Neural,
                .ready_time_us = window.finish_us,
                .duration_us = request.neural.latency_us
            });
        }
    }

    return result;
}

} // namespace edgeshift