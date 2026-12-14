#include "worker.hpp"

#include <cassert>
#include <iostream>

int main()
{
    using namespace edgeshift;

    WorkerState worker{};

    // R1 arrives at 0 ms and runs for 20 ms.
    const auto r1 = schedule_operation(worker, 0, 20'000);

    assert(r1.start_us == 0);
    assert(r1.finish_us == 20'000);
    assert(worker.available_at_us == 20'000);

    // R2 arrives at 5 ms but waits for R1.
    const auto r2 = schedule_operation(worker, 5, 15'000);

    assert(r2.start_us == 20'000);
    assert(r2.finish_us == 35'000);
    assert(worker.available_at_us == 35'000);

    // R3 arrives at 10 ms but waits for R2.
    const auto r3 = schedule_operation(worker, 10, 10'000);

    assert(r3.start_us == 35'000);
    assert(r3.finish_us == 45'000);
    assert(worker.available_at_us == 45'000);

    std::cout << "All worker tests passed!\n";
}