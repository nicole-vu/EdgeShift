#include "simulator.hpp"

#include <cassert>
#include <iostream>
#include <vector>

int main()
{
    using namespace edgeshift;

    // Create the operations
    const std::vector<InferenceOperation> operations {
        {1, OperationType::Fast, 0, 20'000},
        {2, OperationType::Fast, 5'000, 15'000},
        {1, OperationType::Neural, 20'000, 15'000}
    };

    const auto trace = simulate_operations(operations);

    assert(trace.size() == 3);
    
    assert(trace[0].request_id == 1);
    assert(trace[0].start_us == 0);
    assert(trace[0].finish_us == 20'000);

    assert(trace[1].request_id == 2);
    assert(trace[1].start_us == 20'000);
    assert(trace[1].finish_us == 35'000);
    
    assert(trace[2].request_id == 1);
    assert(trace[2].start_us == 35'000);
    assert(trace[2].finish_us == 50'000);

    std::cout << "All simulator tests passed!\n";
}