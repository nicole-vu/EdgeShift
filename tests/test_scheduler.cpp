#include "scheduler.hpp"

#include <cassert>
#include <iostream> 

int main()
{
    using namespace edgeshift;

    const DecisionInput base{
        .fast_result_valid = true,
        .confidence = 0.95f,
        .confidence_threshold = 0.80f,
        .now_us = 50'000,
        .deadline_us = 80'000,
        .estimated_neural_time_us = 25'000,
        .safety_margin_us = 10'000
    };

    // Test 1: Confident result
    assert(decide_after_fast(base) == Decision::AcceptFast);

    // Test 2: Not enough time for B
    auto test2 = base;
    test2.confidence = 0.61f;

    assert(decide_after_fast(test2) == Decision::Abstain);

    // Test 3: Enough time for B
    auto test3 = test2;
    test3.now_us = 30'000;

    assert(decide_after_fast(test3) == Decision::RunNeural);

    // Test 4: Exactly enough time
    auto test4 = test2;
    test4.now_us = 45'000;

    assert(decide_after_fast(test4) == Decision::RunNeural);

    // Test 5: Deadline expired
    auto test5 = base;
    test5.now_us = 85'000;

    assert(decide_after_fast(test5) == Decision::Abstain);

    // Test 6: Invalid fast result
    auto test6 = base;
    test6.fast_result_valid = false;

    assert(decide_after_fast(test6) == Decision::Abstain);

    std::cout << "All scheduler tests passed!\n";
}