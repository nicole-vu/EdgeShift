#include "simulator.hpp"

#include <cassert>
#include <iostream>
#include <vector>

int main()
{
    using namespace edgeshift;

    const std::vector<WorkloadRecord> workload{
        {
            1, 0, 100'000, 2,
            {1, 0.60f, 20'000, true},
            {2, 0.95f, 15'000, true}
        },
        {
            2, 5'000, 60'000, 0,
            {0, 0.95f, 15'000, true},
            {0, 0.98f, 20'000, true}
        }
    };

    const auto result = simulate_workload(
        workload,
        Policy::EdgeShift,
        0.80f,
        15'000,  // Estimated A duration
        15'000,  // Estimated B duration
        5'000    // Safety margin
    );

    assert(result.trace.size() == 3);

    // R1 executes A.
    assert(result.trace[0].request_id == 1);
    assert(result.trace[0].type == OperationType::Fast);
    assert(result.trace[0].start_us == 0);
    assert(result.trace[0].finish_us == 20'000);

    // R2 was waiting before R1 requested B.
    assert(result.trace[1].request_id == 2);
    assert(result.trace[1].type == OperationType::Fast);
    assert(result.trace[1].start_us == 20'000);
    assert(result.trace[1].finish_us == 35'000);

    // R1 executes B afterward.
    assert(result.trace[2].request_id == 1);
    assert(result.trace[2].type == OperationType::Neural);
    assert(result.trace[2].start_us == 35'000);
    assert(result.trace[2].finish_us == 50'000);

    assert(result.outcomes[0].produced_prediction);
    assert(result.outcomes[0].predicted_class == 2);

    assert(result.outcomes[1].produced_prediction);
    assert(result.outcomes[1].predicted_class == 0);

    // R1 needs B, but R2 is already waiting for A.
    const std::vector<WorkloadRecord> tight_workload{
        {
            1, 0, 45'000, 2,
            {1, 0.60f, 20'000, true},
            {2, 0.95f, 15'000, true}
        },
        {
            2, 5'000, 100'000, 0,
            {0, 0.95f, 15'000, true},
            {0, 0.98f, 20'000, true}
        }
    };

    const auto tight = simulate_workload(
        tight_workload,
        Policy::EdgeShift,
        0.80f,
        15'000,
        15'000,
        5'000
    );

    // EdgeShift should skip R1-B due to predicted queue delay.
    assert(tight.trace.size() == 2);
    assert(tight.trace[0].request_id == 1);
    assert(tight.trace[0].type == OperationType::Fast);
    assert(tight.trace[1].request_id == 2);
    assert(tight.trace[1].type == OperationType::Fast);

    assert(!tight.outcomes[0].produced_prediction);
    assert(tight.outcomes[1].produced_prediction);

    const auto confidence = simulate_workload(
        tight_workload,
        Policy::ConfidenceOnly,
        0.80f,
        15'000,
        15'000,
        5'000
    );

    // ConfidenceOnly attempts B despite the deadline risk.
    assert(confidence.trace.size() == 3);
    assert(confidence.trace[2].request_id == 1);
    assert(confidence.trace[2].type == OperationType::Neural);
    assert(confidence.trace[2].finish_us == 50'000);

    // B finishes late, so R1 gets no accepted prediction.
    assert(!confidence.outcomes[0].produced_prediction);

    std::cout << "All dynamic workload test passed!\n";
}
