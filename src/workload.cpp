#include "workload.hpp"

#include <random>
#include <stdexcept>

namespace edgeshift {
    
std::vector<WorkloadRecord> generate_workload(const WorkloadConfig& config)
{
    if (config.arrival_pattern == ArrivalPattern::Bursty)
    {
        if (config.burst_size == 0 ||
            config.burst_interval_us >= config.arrival_interval_us)
        {
            throw std::invalid_argument(
                "Invalid burst configuration");
        }
    }
    
    std::mt19937 rng(config.random_seed);

    // Used for drawing random probabilities.
    std::uniform_real_distribution<double> probability(0.0, 1.0);

    // Simulated inference execution times in microseconds
    std::uniform_int_distribution<TimeUs> fast_latency(8'000, 18'000);
    std::uniform_int_distribution<TimeUs> neural_latency(25'000, 45'000);

    // Three symbol classes: LEFT, RIGHT, STOP
    std::uniform_int_distribution<int> class_distribution(0, 2);

    std::vector<WorkloadRecord> workload;
    workload.reserve(config.request_count);

    for (std::size_t i = 0; i < config.request_count; ++i)
    {
        // Draw image difficulty
        const double difficulty_draw = probability(rng);

        Difficulty difficulty;

        if (difficulty_draw < 0.50)
        {
            difficulty = Difficulty::Easy;
        }
        else if (difficulty_draw < 0.80)
        {
            difficulty = Difficulty::Medium;
        }
        else
        {
            difficulty = Difficulty::Hard;
        }

        // Select A/B accuracy and confidence ranges
        double fast_accuracy = 0.0;
        double neural_accuracy = 0.0;
        float confidence_min = 0.0f;
        float confidence_max = 1.0f;

        switch (difficulty)
        {
            case Difficulty::Easy:
                fast_accuracy = 0.95;
                neural_accuracy = 0.98;
                confidence_min = 0.80f;
                confidence_max = 1.00f;
                break;

            case Difficulty::Medium:
                fast_accuracy = 0.70;
                neural_accuracy = 0.90;
                confidence_min = 0.50f;
                confidence_max = 0.85f;
                break;

            case Difficulty::Hard:
                fast_accuracy = 0.40;
                neural_accuracy = 0.75;
                confidence_min = 0.20f;
                confidence_max = 0.65f;
                break;            
        }

        // Generate the correct class and model predictions
        const ClassId true_class = static_cast<ClassId>(class_distribution(rng));
        const bool fast_correct = probability(rng) < fast_accuracy;
        const bool neural_correct = probability(rng) < neural_accuracy;

        // Incorrect predictions are shifted to another valid class
        const ClassId fast_prediction = fast_correct ? true_class : static_cast<ClassId>((true_class + 1) % 3);
        const ClassId neural_prediction = neural_correct ? true_class : static_cast<ClassId>((true_class + 2) % 3);
        
        // Generate confidence and execution times
        std::uniform_real_distribution<float> confidence_distribution(confidence_min, confidence_max);
        const float fast_confidence = confidence_distribution(rng);

        // Method B's confidence is not used for escalation, but we retain it as part of the inference output.
        const float neural_confidence = 0.90f;
        
        // Calculate arrival time based on selected traffic pattern
        TimeUs arrival_time = 0;

        if (config.arrival_pattern == ArrivalPattern::Regular)
        {
            arrival_time = static_cast<TimeUs>(i) * config.arrival_interval_us;
        }
        else
        {
            // A burst contains requests arriving close together
            const std::size_t burst_index = i / config.burst_size;
            const std::size_t position_in_burst = i % config.burst_size;

            const TimeUs burst_period = static_cast<TimeUs>(config.burst_size) * config.arrival_interval_us;

            arrival_time =
                static_cast<TimeUs>(burst_index) * burst_period +
                static_cast<TimeUs>(position_in_burst) *
                config.burst_interval_us;
        }

        const TimeUs deadline = arrival_time + config.relative_deadline_us;

        // Store the request
        workload.push_back(WorkloadRecord{
            .request_id = static_cast<RequestId>(i + 1),
            .arrival_time_us = arrival_time,
            .deadline_us = deadline,
            .true_class = true_class,
            .fast = ModelOutput{
                .predicted_class = fast_prediction,
                .confidence = fast_confidence,
                .latency_us = fast_latency(rng),
                .valid = true
            },
            .neural = ModelOutput{
                .predicted_class = neural_prediction,
                .confidence = neural_confidence,
                .latency_us = neural_latency(rng),
                .valid = true
            }
        });
    }

    return workload;
}

} // namespace edgeshift