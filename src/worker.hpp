#pragma once

#include "scheduler.hpp"

namespace edgeshift {

struct WorkerState {
    TimeUs available_at_us = 0;
};

struct ExecutionWindow {
    TimeUs start_us;
    TimeUs finish_us;
};

ExecutionWindow schedule_operation(
    WorkerState& worker,
    TimeUs ready_time_us,
    TimeUs duration_us
);

} // namespace edgeshift