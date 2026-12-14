
#pragma once

#include <cstdint>

namespace edgeshift {

using TimeUs = std::uint64_t; // Represent time in microsec

enum class Decision {
    AcceptFast,
    RunNeural,
    Abstain
};

struct DecisionInput {
    bool fast_result_valid;
    float confidence;
    float confidence_threshold;

    TimeUs now_us;
    TimeUs deadline_us;

    TimeUs estimated_neural_time_us;
    TimeUs safety_margin_us;
};

Decision decide_after_fast(const DecisionInput& input);

} // namespace edgeshift
