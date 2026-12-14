
#include "scheduler.hpp"

namespace edgeshift {

Decision decide_after_fast(const DecisionInput& input)
{
    // Reject invalid or late results.
    if (!input.fast_result_valid ||
        input.now_us > input.deadline_us)
    {
        return Decision::Abstain;
    }

    // Accept sufficiently confident fast results.
    if (input.confidence >= input.confidence_threshold)
    {
        return Decision::AcceptFast;
    }

    // Calculate time remaining before the deadline.
    const TimeUs remaining =
        input.deadline_us - input.now_us;

    // Check estimated B latency and safety margin
    // without risking unsigned overflow.
    if (input.estimated_neural_time_us <= remaining &&
        input.safety_margin_us <=
            remaining - input.estimated_neural_time_us)
    {
        return Decision::RunNeural;
    }

    return Decision::Abstain;
}

} // namespace edgeshift