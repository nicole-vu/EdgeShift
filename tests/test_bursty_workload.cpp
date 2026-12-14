#include "workload.hpp"

#include <cassert>
#include <iostream>

int main()
{
    using namespace edgeshift;

    const WorkloadConfig config{
        .request_count = 10,
        .random_seed = 42,
        .arrival_interval_us = 20'000,
        .relative_deadline_us = 100'000,
        .arrival_pattern = ArrivalPattern::Bursty,
        .burst_size = 5,
        .burst_interval_us = 2'000
    };

    const auto workload = generate_workload(config);

    assert(workload.size() == 10);

    const TimeUs expected_arrivals[]{
        0, 2'000, 4'000, 6'000, 8'000,
        100'000, 102'000, 104'000,
        106'000, 108'000
    };

    for (std::size_t i = 0; i < workload.size(); ++i)
    {
        assert(workload[i].arrival_time_us ==
               expected_arrivals[i]);

        assert(workload[i].deadline_us ==
               expected_arrivals[i] + 100'000);
    }

    // Same configuration must generate identical workloads.
    const auto repeated = generate_workload(config);

    for (std::size_t i = 0; i < workload.size(); ++i)
    {
        assert(workload[i].arrival_time_us ==
               repeated[i].arrival_time_us);

        assert(workload[i].fast.predicted_class ==
               repeated[i].fast.predicted_class);

        assert(workload[i].neural.latency_us ==
               repeated[i].neural.latency_us);
    }

    std::cout << "Bursty workload tests passed!\n";
}
