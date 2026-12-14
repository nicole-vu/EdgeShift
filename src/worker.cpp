#include "worker.hpp"

#include <algorithm>

namespace edgeshift {

ExecutionWindow schedule_operation(
    WorkerState& worker,
    TimeUs ready_time_us,
    TimeUs duration_us)
{
    const TimeUs start_us = std::max(ready_time_us, worker.available_at_us);

    // Calculate when the operation finishes.
    const TimeUs finish_us = start_us + duration_us;

    // Update the worker's availability.
    worker.available_at_us = finish_us;

    return ExecutionWindow{start_us, finish_us};
}

} // namespace edgeshift
