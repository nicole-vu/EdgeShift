#include "workload.hpp"

#include <cassert>
#include <iostream>

int main()
{
    using namespace edgeshift;

    const WorkloadConfig config{
        .request_count = 100,
        .random_seed = 42,
        .arrival_interval_us = 20'000,
        .relative_deadline_us = 100'000
    };

    const auto first = generate_workload(config);
    const auto second = generate_workload(config);

    assert(first.size() == 100);
    assert(second.size() == 100);

    for (std::size_t i = 0; i < first.size(); ++i)
    {
        const auto& a = first[i];
        const auto& b = second[i];

        assert(a.request_id == b.request_id);
        assert(a.arrival_time_us == b.arrival_time_us);
        assert(a.deadline_us == b.deadline_us);

        assert(a.true_class == b.true_class);

        assert(a.fast.predicted_class == b.fast.predicted_class);
        assert(a.fast.confidence == b.fast.confidence);
        assert(a.fast.latency_us == b.fast.latency_us);

        assert(a.neural.predicted_class == b.neural.predicted_class);
        assert(a.neural.latency_us == b.neural.latency_us);
    }

    std::cout << "All workload reproducibility test passed!\n";
}