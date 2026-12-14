
#include "metrics.hpp"

namespace edgeshift {

void update_metrics(
    SummaryMetrics& metrics,
    const RequestOutcome& outcome,
    const EvaluationResult& evaluation)
{
    metrics.total_requests += 1; 

    if (outcome.produced_prediction)
    {
        metrics.accepted_predictions += 1; 
    }
    else
    {
        metrics.no_result_requests += 1; 
    }

    if (evaluation.correct)
    {
        metrics.correct_predictions += 1;
    }

    if (evaluation.timely_correct)
    {
        metrics.timely_correct_predictions += 1;
    }
}

} // namespace edgeshift
