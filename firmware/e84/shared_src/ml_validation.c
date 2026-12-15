
/******************************************************************************
* File Name:   ml_validation.c
*
* Description: This file contains the implementation of the validation of the
*              machine learning model.
*
* Related Document: See README.md
*
*
*******************************************************************************
* (c) 2025-2026, Infineon Technologies AG, or an affiliate of Infineon
* Technologies AG. All rights reserved.
* This software, associated documentation and materials ("Software") is
* owned by Infineon Technologies AG or one of its affiliates ("Infineon")
* and is protected by and subject to worldwide patent protection, worldwide
* copyright laws, and international treaty provisions. Therefore, you may use
* this Software only as provided in the license agreement accompanying the
* software package from which you obtained this Software. If no license
* agreement applies, then any use, reproduction, modification, translation, or
* compilation of this Software is prohibited without the express written
* permission of Infineon.
*
* Disclaimer: UNLESS OTHERWISE EXPRESSLY AGREED WITH INFINEON, THIS SOFTWARE
* IS PROVIDED AS-IS, WITH NO WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
* INCLUDING, BUT NOT LIMITED TO, ALL WARRANTIES OF NON-INFRINGEMENT OF
* THIRD-PARTY RIGHTS AND IMPLIED WARRANTIES SUCH AS WARRANTIES OF FITNESS FOR A
* SPECIFIC USE/PURPOSE OR MERCHANTABILITY.
* Infineon reserves the right to make changes to the Software without notice.
* You are responsible for properly designing, programming, and testing the
* functionality and safety of your intended application of the Software, as
* well as complying with any legal requirements related to its use. Infineon
* does not guarantee that the Software will be free from intrusion, data theft
* or loss, or other breaches ("Security Breaches"), and Infineon shall have
* no liability arising out of any Security Breaches. Unless otherwise
* explicitly approved by Infineon, the Software may not be used in any
* application where a failure of the Product or any consequences of the use
* thereof can reasonably be expected to result in personal injury.
*******************************************************************************/

#include "ml_validation.h"
#include "elapsed_timer.h"

#include <stdio.h>
#include <stdlib.h>
#include <inttypes.h>
#include <stdint.h>

#ifndef USE_STREAM_DATA
#include MTB_ML_INCLUDE_MODEL_X_DATA_FILE(MODEL_NAME)
#include MTB_ML_INCLUDE_MODEL_Y_DATA_FILE(MODEL_NAME)
#endif

#define SUCCESS_RATE       (98.0f)
#define DEFAULT_TIMEOUT_MS (5000u)

static mtb_ml_model_t *model_obj;
static MTB_ML_DATA_T *result_buffer;

/******************************************************************************
 * EdgeShift L2.2: Real inference timing
 ******************************************************************************/

#define EDGESHIFT_TIMING_SAMPLES (5u)

static uint32_t edgeshift_invoke_count = 0u;

static cy_rslt_t edgeshift_timed_invoke(void)
{
    uint64_t start_tick = 0u;
    uint64_t end_tick = 0u;

    int start_status = elapsed_timer_get_tick(&start_tick);
    cy_rslt_t result = mtb_ml_model_invoke(model_obj);
    int end_status = elapsed_timer_get_tick(&end_tick);

    if (edgeshift_invoke_count < EDGESHIFT_TIMING_SAMPLES)
    {
        if ((start_status == 0) &&
            (end_status == 0) &&
            (end_tick >= start_tick) &&
            ((end_tick - start_tick) <= UINT32_MAX))
        {
            printf(
                "EDGESHIFT_V2,sample=%u,ticks=%u,result=%u\r\n",
                (unsigned int)edgeshift_invoke_count,
                (unsigned int)(end_tick - start_tick),
                (unsigned int)result
            );
        }
        else
        {
            printf(
                "EDGESHIFT_V2,sample=%u,timer_error=%d/%d\r\n",
                (unsigned int)edgeshift_invoke_count,
                start_status,
                end_status
            );
        }
    }

    edgeshift_invoke_count++;
    return result;
}

#ifndef USE_STREAM_DATA

static int model_output_size;

static float calculate_mae(const float *pred,
                           const float *ref,
                           int size)
{
    if (pred == NULL || ref == NULL || size <= 0)
    {
        return CALCULATE_MAE_ERROR;
    }

    float mae_current = 0.0f;

    for (int k = 0; k < size; k++)
    {
        float diff = pred[k] - ref[k];
        mae_current += (diff < 0.0f) ? -diff : diff;
    }

    return mae_current / (float)size;
}

static void dequantize_reference(const MTB_ML_DATA_T *ref,
                                 float *dst,
                                 int size,
                                 float scale,
                                 int zero_point,
                                 int type_size)
{
    for (int k = 0; k < size; k++)
    {
        if (type_size == sizeof(float))
        {
            dst[k] = ((const float *)ref)[k];
        }
        else
        {
            dst[k] = ((float)ref[k] - (float)zero_point) * scale;
        }
    }
}

#endif /* USE_STREAM_DATA */

/******************************************************************************
 * Initialize the neural network
 ******************************************************************************/

cy_rslt_t ml_validation_init(mtb_ml_profile_config_t profile_cfg,
                             mtb_ml_model_bin_t *model_bin)
{
    cy_rslt_t result;

    result = mtb_ml_model_init(model_bin, NULL, &model_obj);

    if (CY_RSLT_SUCCESS != result)
    {
        printf(
            "MTB ML initialization failure: %lu\r\n",
            (unsigned long)result
        );
        return result;
    }

    mtb_ml_model_profile_config(model_obj, profile_cfg);

    result_buffer = (MTB_ML_DATA_T *)
        malloc(model_obj->output_concat_bytes);

    if (result_buffer == NULL)
    {
        printf("ERROR: Allocating memory for result_buffer\r\n");
        mtb_ml_model_deinit(model_obj);
        return MTB_ML_RESULT_ALLOC_ERR;
    }

    mtb_ml_utils_print_model_info(model_obj);

    return CY_RSLT_SUCCESS;
}

#ifndef USE_STREAM_DATA

/******************************************************************************
 * EdgeShift L2.4: Four-policy scheduling demonstration
 *
 * Real N path: CM55 + U55 inference using existing model samples.
 * Synthetic F path: Timed busy-wait only; NO classifier output.
 *
 * Arrivals, deadlines, and confidence values are synthetic.
 * All four policies use the same request definitions.
 ******************************************************************************/

#if !defined(RNN_STREAMING)

#define EDGESHIFT_REQUEST_COUNT  (8u)
#define EDGESHIFT_QUEUE_CAPACITY (8u)
#define EDGESHIFT_DEADLINE_TICKS (900000u)
#define EDGESHIFT_FAST_TICKS     (90000u)
#define EDGESHIFT_NEURAL_EST     (290000u)
#define EDGESHIFT_MARGIN_TICKS  (20000u)
#define EDGESHIFT_CONF_LIMIT    (75u)

static const uint32_t edgeshift_arrivals[EDGESHIFT_REQUEST_COUNT] =
{
    0u, 0u, 100000u, 150000u,
    300000u, 450000u, 600000u, 750000u
};

static const uint8_t edgeshift_confidences[EDGESHIFT_REQUEST_COUNT] =
{
    30u, 82u, 61u, 94u,
    40u, 88u, 52u, 72u
};

typedef enum
{
    EDGESHIFT_FAST_ONLY = 0,
    EDGESHIFT_NEURAL_ONLY,
    EDGESHIFT_CONFIDENCE_ONLY,
    EDGESHIFT_ADAPTIVE,
    EDGESHIFT_POLICY_COUNT
} edgeshift_policy_t;

typedef struct
{
    uint32_t arrival;
    uint32_t deadline;
    uint32_t start;
    uint32_t finish;
    uint32_t result;

    uint8_t confidence;
    uint8_t neural;
    uint8_t met;
} edgeshift_request_t;

/******************************************************************************
 * Policy names
 ******************************************************************************/

static const char *edgeshift_policy_name(edgeshift_policy_t policy)
{
    switch (policy)
    {
        case EDGESHIFT_FAST_ONLY:
            return "FastOnly";

        case EDGESHIFT_NEURAL_ONLY:
            return "NeuralOnly";

        case EDGESHIFT_CONFIDENCE_ONLY:
            return "ConfidenceOnly";

        case EDGESHIFT_ADAPTIVE:
            return "EdgeShift";

        default:
            return "UNKNOWN";
    }
}

/******************************************************************************
 * Select inference path
 *
 * Return 1: Real neural inference
 * Return 0: Synthetic fast path
 ******************************************************************************/

static uint8_t edgeshift_choose_neural(
    edgeshift_policy_t policy,
    uint8_t confidence,
    uint32_t now,
    uint32_t deadline)
{
    if (policy == EDGESHIFT_FAST_ONLY)
    {
        return 0u;
    }

    if (policy == EDGESHIFT_NEURAL_ONLY)
    {
        return 1u;
    }

    if (confidence >= EDGESHIFT_CONF_LIMIT)
    {
        return 0u;
    }

    if (policy == EDGESHIFT_CONFIDENCE_ONLY)
    {
        return 1u;
    }

    /*
     * EdgeShift:
     * Use neural inference only when confidence is low
     * and the predicted service time fits the remaining slack.
     */
    if (now >= deadline)
    {
        return 0u;
    }

    return (deadline - now >=
            EDGESHIFT_NEURAL_EST + EDGESHIFT_MARGIN_TICKS)
           ? 1u : 0u;
}

/******************************************************************************
 * Execute a workload with one selected scheduling policy
 ******************************************************************************/

static cy_rslt_t edgeshift_run_policy(
    edgeshift_policy_t policy,
    const mtb_ml_x_file_header_t *header,
    int file_input_size)
{
    edgeshift_request_t req[EDGESHIFT_REQUEST_COUNT] = {0};

    uint8_t fifo[EDGESHIFT_QUEUE_CAPACITY] = {0};

    uint32_t head = 0u;
    uint32_t tail = 0u;
    uint32_t count = 0u;

    uint32_t arrived = 0u;
    uint32_t completed = 0u;
    uint32_t met = 0u;
    uint32_t neural_count = 0u;

    uint64_t epoch = 0u;
    uint64_t now = 0u;
    uint64_t finish = 0u;

    const MTB_ML_DATA_T *input_base =
        (const MTB_ML_DATA_T *)(
            (const uint8_t *)header + sizeof(*header)
        );

    /* Initialize identical requests for every policy. */
    for (uint32_t i = 0u;
         i < EDGESHIFT_REQUEST_COUNT;
         ++i)
    {
        req[i].arrival = edgeshift_arrivals[i];
        req[i].deadline =
            edgeshift_arrivals[i] + EDGESHIFT_DEADLINE_TICKS;

        req[i].confidence = edgeshift_confidences[i];
    }

    if (elapsed_timer_get_tick(&epoch) != 0)
    {
        return MTB_ML_RESULT_INFERENCE_ERROR;
    }

    /*
     * One non-preemptive worker with a bounded FIFO queue.
     */
    while (completed < EDGESHIFT_REQUEST_COUNT)
    {
        if ((elapsed_timer_get_tick(&now) != 0) ||
            (now < epoch) ||
            (now - epoch > UINT32_MAX))
        {
            return MTB_ML_RESULT_INFERENCE_ERROR;
        }

        uint32_t current = (uint32_t)(now - epoch);

        /* Admit requests that have reached their arrival time. */
        while ((arrived < EDGESHIFT_REQUEST_COUNT) &&
               (edgeshift_arrivals[arrived] <= current))
        {
            if (count >= EDGESHIFT_QUEUE_CAPACITY)
            {
                return MTB_ML_RESULT_INFERENCE_ERROR;
            }

            fifo[tail] = (uint8_t)arrived;
            arrived++;

            tail = (tail + 1u) % EDGESHIFT_QUEUE_CAPACITY;
            count++;
        }

        if (count == 0u)
        {
            continue;
        }

        /* Dispatch the oldest request. */
        uint32_t id = fifo[head];

        head = (head + 1u) % EDGESHIFT_QUEUE_CAPACITY;
        count--;

        edgeshift_request_t *r = &req[id];

        r->start = current;

        r->neural = edgeshift_choose_neural(
            policy,
            r->confidence,
            current,
            r->deadline
        );

        if (r->neural)
        {
            /*
             * Execute real ML inference on the NPU.
             * Each request uses an existing validation sample.
             */
            const MTB_ML_DATA_T *sample =
                input_base +
                id * (uint32_t)file_input_size;

            for (int j = 0;
                 j < model_obj->input_count;
                 ++j)
            {
                MTB_ML_DATA_T *tensor_data =
                    (MTB_ML_DATA_T *)(
                        (const uint8_t *)sample +
                        model_obj->inputs[j].concat_offset_bytes
                    );

                cy_rslt_t load = mtb_ml_model_inputs(
                    model_obj,
                    tensor_data,
                    j
                );

                if (load != MTB_ML_RESULT_SUCCESS)
                {
                    return load;
                }
            }

            cy_rslt_t invoke =
                mtb_ml_model_invoke(model_obj);

            if (invoke != MTB_ML_RESULT_SUCCESS)
            {
                return invoke;
            }

            invoke = mtb_ml_model_load_output(
                model_obj,
                &result_buffer
            );

            if (invoke != MTB_ML_RESULT_SUCCESS)
            {
                return invoke;
            }

            neural_count++;
            r->result = (uint32_t)invoke;
        }
        else
        {
            /*
             * Synthetic fast path.
             *
             * This busy-wait models processing latency,
             * but does not produce an ML prediction.
             */
            uint64_t fast_begin = 0u;
            uint64_t fast_now = 0u;

            if (elapsed_timer_get_tick(&fast_begin) != 0)
            {
                return MTB_ML_RESULT_INFERENCE_ERROR;
            }

            do
            {
                if ((elapsed_timer_get_tick(&fast_now) != 0) ||
                    (fast_now < fast_begin))
                {
                    return MTB_ML_RESULT_INFERENCE_ERROR;
                }

            } while ((fast_now - fast_begin) <
                     EDGESHIFT_FAST_TICKS);

            /*
             * This result means the simulated job completed,
             * NOT that a classifier was correct.
             */
            r->result = 0u;
        }

        if ((elapsed_timer_get_tick(&finish) != 0) ||
            (finish < epoch) ||
            (finish - epoch > UINT32_MAX))
        {
            return MTB_ML_RESULT_INFERENCE_ERROR;
        }

        r->finish = (uint32_t)(finish - epoch);

        r->met =
            (r->finish <= r->deadline) ? 1u : 0u;

        met += r->met;
        completed++;
    }

    /*
     * Print after the trial so UART transmission
     * does not affect measured scheduling time.
     */
    printf(
        "\r\nEDGESHIFT_POLICY_BEGIN,name=%s\r\n",
        edgeshift_policy_name(policy)
    );

    for (uint32_t i = 0u;
         i < EDGESHIFT_REQUEST_COUNT;
         ++i)
    {
        const edgeshift_request_t *r = &req[i];

        printf(
            "POLICY_REQ,policy=%s,id=%u,"
            "arrival=%u,deadline=%u,"
            "conf=%u,path=%c,"
            "start=%u,finish=%u,wait=%u,"
            "met=%u,result=%u\r\n",
            edgeshift_policy_name(policy),
            (unsigned int)i,
            (unsigned int)r->arrival,
            (unsigned int)r->deadline,
            (unsigned int)r->confidence,
            r->neural ? 'N' : 'F',
            (unsigned int)r->start,
            (unsigned int)r->finish,
            (unsigned int)(r->start - r->arrival),
            (unsigned int)r->met,
            (unsigned int)r->result
        );
    }

    printf(
        "EDGESHIFT_POLICY_END,name=%s,"
        "completed=%u,met=%u,missed=%u,"
        "neural=%u,synthetic_fast=%u\r\n",
        edgeshift_policy_name(policy),
        (unsigned int)completed,
        (unsigned int)met,
        (unsigned int)(completed - met),
        (unsigned int)neural_count,
        (unsigned int)(completed - neural_count)
    );

    return CY_RSLT_SUCCESS;
}

/******************************************************************************
 * Run all four scheduling policies
 ******************************************************************************/

static cy_rslt_t edgeshift_run_four_policies(
    const mtb_ml_x_file_header_t *header,
    int file_input_size)
{
    if ((header == NULL) ||
        (file_input_size <= 0) ||
        (header->num_of_samples < EDGESHIFT_REQUEST_COUNT))
    {
        printf("EDGESHIFT_ERROR,invalid_inputs\r\n");
        return MTB_ML_RESULT_BAD_ARG;
    }

    printf(
        "EDGESHIFT_L24_BEGIN,requests=8,"
        "fast_ticks=90000,"
        "neural_est_ticks=290000,"
        "deadline_offset=900000\r\n"
    );

    printf(
        "EDGESHIFT_NOTE,fast_path_is_synthetic_no_prediction\r\n"
    );

    for (int policy = 0;
         policy < (int)EDGESHIFT_POLICY_COUNT;
         ++policy)
    {
        cy_rslt_t result = edgeshift_run_policy(
            (edgeshift_policy_t)policy,
            header,
            file_input_size
        );

        if (result != CY_RSLT_SUCCESS)
        {
            printf(
                "EDGESHIFT_ERROR,policy=%s,result=%u\r\n",
                edgeshift_policy_name(
                    (edgeshift_policy_t)policy
                ),
                (unsigned int)result
            );

            return result;
        }
    }

    printf("EDGESHIFT_L24_END\r\n");

    return CY_RSLT_SUCCESS;
}

#endif /* !RNN_STREAMING */

/******************************************************************************
 * Local model validation and hardware policy experiment
 ******************************************************************************/

cy_rslt_t ml_validation_local_task(void)
{
    MTB_ML_DATA_T *input_reference;
    MTB_ML_DATA_T *output_reference;

    uint32_t num_loop;
    cy_rslt_t result;

    int file_input_size;

    int model_input_size =
        (int)(model_obj->input_concat_bytes /
              model_obj->input_type_size);

    int output_count = model_obj->output_count;

    model_output_size =
        (int)(model_obj->output_concat_bytes /
              model_obj->output_type_size);

    float *output_float_buffer = NULL;
    float *ref_float_buffer = NULL;

    int max_output_elements = 0;

    uint32_t *correct_result = NULL;
    float *mae_sum = NULL;
    float *mae_max = NULL;

    mtb_ml_x_file_header_t *x_file_header =
        (mtb_ml_x_file_header_t *)
        MTB_ML_MODEL_X_DATA_BIN(MODEL_NAME);

    input_reference =
        (MTB_ML_DATA_T *)(
            ((uint32_t)x_file_header) +
            sizeof(*x_file_header)
        );

    output_reference =
        (MTB_ML_DATA_T *)
        MTB_ML_MODEL_Y_DATA_BIN(MODEL_NAME);

    num_loop = x_file_header->num_of_samples;
    file_input_size = x_file_header->input_size;

#if defined(RNN_STREAMING)

    model_obj->recurrent_ts_size =
        x_file_header->recurrent_ts_size;

    if (model_obj->recurrent_ts_size <= 0)
    {
        printf(
            "This is not a RNN model (%d). "
            "Set the NN_RNN_MODEL variable to NO "
            "in the Makefile, aborting...\r\n",
            model_obj->recurrent_ts_size
        );

        return MTB_ML_RESULT_MISMATCH_DATA_TYPE;
    }

    if ((file_input_size /
         model_obj->recurrent_ts_size) != model_input_size)
    {
        printf(
            "Data size error, file input size=%d, "
            "model input size=%d, "
            "recurrent time series size=%d\r\n",
            file_input_size,
            model_input_size,
            model_obj->recurrent_ts_size
        );

        return MTB_ML_RESULT_MISMATCH_DATA_TYPE;
    }

    MTB_ML_DATA_T *input_slice =
        (MTB_ML_DATA_T *)malloc(
            model_input_size *
            model_obj->input_type_size
        );

    if (input_slice == NULL)
    {
        printf("ERROR: Allocating memory for input slice\r\n");
        return MTB_ML_RESULT_ALLOC_ERR;
    }

#else

    if (file_input_size != model_input_size)
    {
        printf(
            "Input buffer size error, file input size=%d, "
            "model input size=%d, aborting...\r\n",
            file_input_size,
            model_input_size
        );

        return MTB_ML_RESULT_MISMATCH_DATA_TYPE;
    }

#endif /* RNN_STREAMING */

    for (int i = 0; i < output_count; i++)
    {
        if ((int)model_obj->outputs[i].elements >
            max_output_elements)
        {
            max_output_elements =
                (int)model_obj->outputs[i].elements;
        }
    }

    output_float_buffer =
        (float *)malloc(
            max_output_elements * sizeof(float)
        );

    ref_float_buffer =
        (float *)malloc(
            max_output_elements * sizeof(float)
        );

    correct_result =
        (uint32_t *)calloc(
            output_count,
            sizeof(uint32_t)
        );

    mae_sum =
        (float *)calloc(
            output_count,
            sizeof(float)
        );

    mae_max =
        (float *)calloc(
            output_count,
            sizeof(float)
        );

    if ((output_float_buffer == NULL) ||
        (ref_float_buffer == NULL) ||
        (correct_result == NULL) ||
        (mae_sum == NULL) ||
        (mae_max == NULL))
    {
        printf(
            "Failed to allocate memory for validation buffers\r\n"
        );

        free(output_float_buffer);
        free(ref_float_buffer);
        free(correct_result);
        free(mae_sum);
        free(mae_max);

#if defined(RNN_STREAMING)
        free(input_slice);
#endif

        return MTB_ML_RESULT_ALLOC_ERR;
    }

    /*
     * Original 100-sample validation loop.
     */
    for (uint32_t j = 0; j < num_loop; j++)
    {
#if defined(RNN_STREAMING)

        result =
            mtb_ml_model_rnn_reset_all_parameters(model_obj);

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            printf(
                "ERROR: failed to reset model parameters\r\n"
            );

            goto cleanup;
        }

        for (int i = 0;
             i < model_obj->recurrent_ts_size;
             i++)
        {
            for (int z = 0;
                 z < model_input_size;
                 z++)
            {
                input_slice[z] =
                    input_reference[i * model_input_size + z];
            }

            for (int input_idx = 0;
                 input_idx < model_obj->input_count;
                 input_idx++)
            {
                MTB_ML_DATA_T *input_tensor_data =
                    (MTB_ML_DATA_T *)(
                        (uint8_t *)input_slice +
                        model_obj->inputs[input_idx]
                            .concat_offset_bytes
                    );

                result = mtb_ml_model_inputs(
                    model_obj,
                    input_tensor_data,
                    input_idx
                );

                if (MTB_ML_RESULT_SUCCESS != result)
                {
                    goto cleanup;
                }
            }

            result = edgeshift_timed_invoke();

            if (MTB_ML_RESULT_SUCCESS != result)
            {
                goto cleanup;
            }
        }

#else

        for (int input_idx = 0;
             input_idx < model_obj->input_count;
             input_idx++)
        {
            MTB_ML_DATA_T *input_tensor_data =
                (MTB_ML_DATA_T *)(
                    (uint8_t *)input_reference +
                    model_obj->inputs[input_idx]
                        .concat_offset_bytes
                );

            result = mtb_ml_model_inputs(
                model_obj,
                input_tensor_data,
                input_idx
            );

            if (MTB_ML_RESULT_SUCCESS != result)
            {
                goto cleanup;
            }
        }

        result = edgeshift_timed_invoke();

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            goto cleanup;
        }

#endif /* RNN_STREAMING */

        result = mtb_ml_model_load_output(
            model_obj,
            &result_buffer
        );

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            goto cleanup;
        }

        for (int i = 0; i < output_count; i++)
        {
            int elements =
                (int)model_obj->outputs[i].elements;

            result =
                mtb_ml_utils_model_dequantize_tensor(
                    model_obj,
                    i,
                    output_float_buffer,
                    (size_t)elements
                );

            if (MTB_ML_RESULT_SUCCESS != result)
            {
                goto cleanup;
            }

            MTB_ML_DATA_T *ref_ptr =
                output_reference +
                (model_obj->outputs[i].concat_offset_bytes /
                 model_obj->output_type_size);

            dequantize_reference(
                ref_ptr,
                ref_float_buffer,
                elements,
                model_obj->outputs[i].scale,
                model_obj->outputs[i].zero_point,
                model_obj->output_type_size
            );

            int res_max_idx =
                mtb_ml_utils_find_max_flt(
                    output_float_buffer,
                    elements
                );

            int ref_max_idx =
                mtb_ml_utils_find_max_flt(
                    ref_float_buffer,
                    elements
                );

            if (res_max_idx == ref_max_idx)
            {
                correct_result[i]++;
            }

            float mae_current = calculate_mae(
                output_float_buffer,
                ref_float_buffer,
                elements
            );

            if (CALCULATE_MAE_ERROR == mae_current)
            {
                printf(
                    "Invalid arguments passed to calculate_mae\r\n"
                );

                result = MTB_ML_RESULT_BAD_ARG;
                goto cleanup;
            }

            mae_sum[i] += mae_current;

            if (mae_current > mae_max[i])
            {
                mae_max[i] = mae_current;
            }
        }

        input_reference += file_input_size;
        output_reference += model_output_size;
    }

    /*
     * Print the original model profiling results.
     */
    mtb_ml_model_profile_log(model_obj);

    printf(
        "***************************************************\r\n"
    );

    for (int i = 0; i < output_count; i++)
    {
        float success_rate =
            (num_loop != 0)
            ? ((float)correct_result[i] * 100.0f /
               (float)num_loop)
            : 0.0f;

        float mae_avg =
            (num_loop != 0)
            ? (mae_sum[i] / (float)num_loop)
            : 0.0f;

        printf(
            "data_out_%d: %s accuracy=%3.2f%%, total_cnt=%d\r\n",
            i,
            (success_rate >= SUCCESS_RATE) ? "PASS" : "FAIL",
            success_rate,
            (int)num_loop
        );

        printf(
            "  Average Mean Absolute Error: %.8f\r\n",
            mae_avg
        );

        printf(
            "  Maximum Mean Absolute Error: %.8f\r\n",
            mae_max[i]
        );

        if (i < output_count - 1)
        {
            printf("\r\n");
        }
    }

    printf(
        "***************************************************\r\n"
    );

    /*
     * Run the EdgeShift L2.4 experiment after validation.
     */
#if !defined(RNN_STREAMING)

    result = edgeshift_run_four_policies(
        x_file_header,
        file_input_size
    );

    if (result != CY_RSLT_SUCCESS)
    {
        goto cleanup;
    }

#endif /* !RNN_STREAMING */

    result = CY_RSLT_SUCCESS;

cleanup:

    free(output_float_buffer);
    free(ref_float_buffer);
    free(correct_result);
    free(mae_sum);
    free(mae_max);

#if defined(RNN_STREAMING)
    free(input_slice);
#endif

    return result;
}

#endif /* USE_STREAM_DATA */

/******************************************************************************
 * Streaming validation mode
 ******************************************************************************/

#ifdef USE_STREAM_DATA

cy_rslt_t ml_validation_stream_task(
    mtb_ml_stream_interface_t *iface)
{
    cy_rslt_t result = MTB_ML_RESULT_SUCCESS;

    result = mtb_ml_stream_init(iface, model_obj);

    if (CY_RSLT_SUCCESS != result)
    {
        printf(
            "MTB ML streaming init failure: %lu\r\n",
            (unsigned long)result
        );

        return result;
    }

    MTB_ML_DATA_T *rx_buf =
        (MTB_ML_DATA_T *)malloc(
            iface->input_size *
            model_obj->input_type_size
        );

    if (!rx_buf)
    {
        printf("ERROR: Allocating memory for rx_buf\r\n");
        return MTB_ML_RESULT_ALLOC_ERR;
    }

    uint32_t rx_timeout_ms =
        (1000 * iface->input_size *
         model_obj->input_type_size) / 1024;

    if (rx_timeout_ms < DEFAULT_TIMEOUT_MS)
    {
        rx_timeout_ms = DEFAULT_TIMEOUT_MS;
    }

    uint32_t tx_timeout_ms =
        (1000 * model_obj->output_size *
         model_obj->output_type_size) / 1024;

    if (tx_timeout_ms < DEFAULT_TIMEOUT_MS)
    {
        tx_timeout_ms = DEFAULT_TIMEOUT_MS;
    }

    int num_of_inferences =
        iface->x_data_info.num_of_samples;

#if defined(RNN_STREAMING)

    model_obj->recurrent_ts_size =
        iface->x_data_info.recurrent_ts_size;

    num_of_inferences *= model_obj->recurrent_ts_size;

#endif /* RNN_STREAMING */

    for (int i = 0; i < num_of_inferences; i++)
    {
#if defined(RNN_STREAMING)

        if ((i % model_obj->recurrent_ts_size) == 0)

#endif /* RNN_STREAMING */

        {
            result =
                mtb_ml_model_rnn_reset_all_parameters(
                    model_obj
                );
        }

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            printf(
                "ERROR: failed to reset model parameters\r\n"
            );

            free(rx_buf);
            return MTB_ML_RESULT_INFERENCE_ERROR;
        }

        result = mtb_ml_stream_input_data(
            iface,
            rx_buf,
            rx_timeout_ms
        );

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            printf(
                "ERROR: Failed to receive input data from host.\r\n"
            );

            break;
        }

        for (int input_idx = 0;
             input_idx < model_obj->input_count;
             input_idx++)
        {
            MTB_ML_DATA_T *input_tensor_data =
                (MTB_ML_DATA_T *)(
                    (uint8_t *)rx_buf +
                    model_obj->inputs[input_idx]
                        .concat_offset_bytes
                );

            result = mtb_ml_model_inputs(
                model_obj,
                input_tensor_data,
                input_idx
            );

            if (MTB_ML_RESULT_SUCCESS != result)
            {
                free(rx_buf);
                return result;
            }
        }

        result = edgeshift_timed_invoke();

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            free(rx_buf);
            return result;
        }

        result = mtb_ml_model_load_output(
            model_obj,
            &result_buffer
        );

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            free(rx_buf);
            return result;
        }

#if defined(RNN_STREAMING)

        if (((i + 1) %
             model_obj->recurrent_ts_size) == 0)

#endif /* RNN_STREAMING */

        {
            result = mtb_ml_stream_output_data(
                iface,
                result_buffer,
                tx_timeout_ms
            );
        }

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            printf(
                "ERROR: Failed to send output data to host\r\n"
            );

            free(rx_buf);
            return MTB_ML_RESULT_COMM_ERROR;
        }
    }

    free(rx_buf);

    result = mtb_ml_model_profile_log(model_obj);

    if (MTB_ML_RESULT_SUCCESS != result)
    {
        printf(
            "ERROR: Failed to generate profile log.\r\n"
        );

        return MTB_ML_RESULT_BAD_MODEL;
    }

    return mtb_ml_inform_host_done(
        iface,
        DEFAULT_TIMEOUT_MS
    );
}

#endif /* USE_STREAM_DATA */

/* [] END OF FILE */
