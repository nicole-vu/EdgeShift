#include "evaluator.hpp"

namespace edgeshift {

EvaluationResult evaluate_request(
    const WorkloadRecord& request,
    const RequestOutcome& outcome)
{
    const bool correct = outcome.produced_prediction && (outcome.predicted_class == request.true_class);

    const bool on_time = outcome.produced_prediction && (outcome.completion_time_us <= request.deadline_us);

    const bool timely_correct = correct && on_time;

    return EvaluationResult{
        .correct = correct,
        .on_time = on_time,  
        .timely_correct = timely_correct
    };
}

} // namespace edgeshift
