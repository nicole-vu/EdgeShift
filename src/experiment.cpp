#include "experiment.hpp"

namespace edgeshift {

RequestOutcome run_request(
    const WorkloadRecord& request,
    Policy policy,
    float confidence_threshold,
    TimeUs safety_margin_us)
{
    RequestOutcome outcome{
        .request_id = request.request_id,
        .policy = policy,
        .produced_prediction = false,
        .predicted_class = 0,
        .completion_time_us = request.arrival_time_us
    };

    if (policy == Policy::FastOnly)
    {
        const TimeUs finish = request.arrival_time_us + request.fast.latency_us;

        outcome.completion_time_us = finish;

        if (request.fast.valid && finish <= request.deadline_us)
        {
            outcome.produced_prediction = true;
            outcome.predicted_class = request.fast.predicted_class;
        }
    }
    else if (policy == Policy::NeuralOnly)
    {
        const TimeUs finish = request.arrival_time_us + request.neural.latency_us;

        outcome.completion_time_us = finish;

        if (request.neural.valid && finish <= request.deadline_us)
        {
            outcome.produced_prediction = true;
            outcome.predicted_class = request.neural.predicted_class;
        }
    }
    else if (policy == Policy::ConfidenceOnly)
    {
        const TimeUs fast_finish = request.arrival_time_us + request.fast.latency_us;

        if (!request.fast.valid || fast_finish > request.deadline_us)
        {
            outcome.completion_time_us = fast_finish;
            return outcome;
        }

        if (request.fast.confidence >= confidence_threshold)
        {
            outcome.produced_prediction = true;
            outcome.predicted_class = request.fast.predicted_class;
            outcome.completion_time_us = fast_finish;
            return outcome;
        }

        const TimeUs neural_finish = fast_finish + request.neural.latency_us;

        outcome.completion_time_us = neural_finish;

        if (request.neural.valid &&
            neural_finish <= request.deadline_us)
        {
            outcome.produced_prediction = true;
            outcome.predicted_class = request.neural.predicted_class;
        }
    }
    else if (policy == Policy::EdgeShift)
    {
        const TimeUs fast_finish = request.arrival_time_us + request.fast.latency_us;

        const DecisionInput input{
            .fast_result_valid = request.fast.valid,
            .confidence = request.fast.confidence,
            .confidence_threshold = confidence_threshold,
            .now_us = fast_finish,
            .deadline_us = request.deadline_us,
            .estimated_neural_time_us = request.neural.latency_us,
            .safety_margin_us = safety_margin_us
        };

        const Decision decision = decide_after_fast(input);

        if (decision == Decision::AcceptFast)
        {
            outcome.produced_prediction = true;
            outcome.predicted_class = request.fast.predicted_class;
            outcome.completion_time_us = fast_finish;
        }
        else if (decision == Decision::RunNeural)
        {
            const TimeUs neural_finish = fast_finish + request.neural.latency_us;

            outcome.completion_time_us = neural_finish;

            if (request.neural.valid &&
                neural_finish <= request.deadline_us)
            {
                outcome.produced_prediction = true;
                outcome.predicted_class = request.neural.predicted_class;
            }
        }
        else
        {
            outcome.completion_time_us = fast_finish;
        }
    }

    return outcome;
}

} // namespace edgeshift
