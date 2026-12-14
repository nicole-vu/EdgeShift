#pragma once

#include "experiment.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace edgeshift {
    
enum class Difficulty {
    Easy,
    Medium,
    Hard
};

enum class ArrivalPattern {
    Regular,
    Bursty
};

struct WorkloadConfig {
    std::size_t request_count = 100;
    std::uint32_t random_seed = 42;

    TimeUs arrival_interval_us = 20'000;
    TimeUs relative_deadline_us = 100'000;

    ArrivalPattern arrival_pattern = ArrivalPattern::Regular;

    std::size_t burst_size = 5;
    TimeUs burst_interval_us = 2'000;
};

std::vector<WorkloadRecord> generate_workload(const WorkloadConfig& config);

} // namespace edgeshift