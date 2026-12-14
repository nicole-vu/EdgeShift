
/******************************************************************************
 * File: ml_validation.c
 * EdgeShift L2.3: FIFO queue and hardware inference
 *
 * Based on the user-supplied Infineon DEEPCRAFT profiler.
 * Original source copyright (c) 2025-2026 Infineon Technologies AG.
 * All rights reserved. Subject to the original license agreement.
 ******************************************************************************/

#include "ml_validation.h"
#include "elapsed_timer.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <inttypes.h>

#ifndef USE_STREAM_DATA
#include MTB_ML_INCLUDE_MODEL_X_DATA_FILE(MODEL_NAME)
#include MTB_ML_INCLUDE_MODEL_Y_DATA_FILE(MODEL_NAME)
#endif

#define SUCCESS_RATE       (98.0f)
#define DEFAULT_TIMEOUT_MS (5000u)

static mtb_ml_model_t *model_obj;
static MTB_ML_DATA_T *result_buffer;

/* L2.2: Actual model invocation timing. */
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
            (end_tick - start_tick <= UINT32_MAX))
        {
            printf("EDGESHIFT_V2,sample=%u,ticks=%u,result=%u\r\n",
                   (unsigned int)edgeshift_invoke_count,
                   (unsigned int)(end_tick - start_tick),
                   (unsigned int)result);
        }
        else
        {
            printf("EDGESHIFT_V2,sample=%u,timer_error=%d/%d\r\n",
                   (unsigned int)edgeshift_invoke_count,
                   start_status,
                   end_status);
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
            dst[k] = ((float)ref[k] -
                      (float)zero_point) * scale;
        }
    }
}

#endif /* USE_STREAM_DATA */

/* Initialize the original model. */
cy_rslt_t ml_validation_init(mtb_ml_profile_config_t profile_cfg,
                             mtb_ml_model_bin_t *model_bin)
{
    cy_rslt_t result;

    result = mtb_ml_model_init(model_bin, NULL, &model_obj);

    if (CY_RSLT_SUCCESS != result)
    {
        printf("MTB ML initialization failure: %lu\r\n",
               (unsigned long)result);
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

/* L2.3: Hardware-executed FIFO queue with synthetic arrivals. */
#if !defined(RNN_STREAMING)

#define EDGESHIFT_QUEUE_CAPACITY (8u)
#define EDGESHIFT_REQUEST_COUNT  (8u)
#define EDGESHIFT_DEADLINE_TICKS (900000u)

static const uint32_t edgeshift_arrivals[EDGESHIFT_REQUEST_COUNT] =
{
    0u, 0u, 100000u, 150000u,
    300000u, 450000u, 600000u, 750000u
};

typedef struct
{
    uint32_t id;
    uint32_t arrival;
    uint32_t deadline;
    uint32_t start;
    uint32_t finish;
    uint32_t result;
    uint8_t met;
} edgeshift_request_t;

static cy_rslt_t edgeshift_run_queue_demo(
    const mtb_ml_x_file_header_t *x_file_header,
    int file_input_size)
{
    edgeshift_request_t requests[EDGESHIFT_REQUEST_COUNT] = {0};
    uint32_t queue[EDGESHIFT_QUEUE_CAPACITY] = {0};

    uint32_t head = 0u;
    uint32_t tail = 0u;
    uint32_t queued = 0u;
    uint32_t next_arrival = 0u;
    uint32_t completed = 0u;
    uint32_t met_count = 0u;

    uint64_t epoch = 0u;
    uint64_t now = 0u;
    uint64_t finish_tick = 0u;

    cy_rslt_t result;

    if (x_file_header == NULL ||
        file_input_size <= 0 ||
        x_file_header->num_of_samples < EDGESHIFT_REQUEST_COUNT)
    {
        printf("EDGESHIFT_QUEUE_ERROR,invalid_input\r\n");
        return MTB_ML_RESULT_BAD_ARG;
    }

    const MTB_ML_DATA_T *input_base =
        (const MTB_ML_DATA_T *)(
            (const uint8_t *)x_file_header +
            sizeof(*x_file_header));

    for (uint32_t i = 0u; i < EDGESHIFT_REQUEST_COUNT; i++)
    {
        requests[i].id = i;
        requests[i].arrival = edgeshift_arrivals[i];
        requests[i].deadline =
            edgeshift_arrivals[i] + EDGESHIFT_DEADLINE_TICKS;
    }

    if (elapsed_timer_get_tick(&epoch) != 0)
    {
        printf("EDGESHIFT_QUEUE_ERROR,epoch_timer\r\n");
        return MTB_ML_RESULT_INFERENCE_ERROR;
    }

    while (completed < EDGESHIFT_REQUEST_COUNT)
    {
        if (elapsed_timer_get_tick(&now) != 0 || now < epoch)
        {
            printf("EDGESHIFT_QUEUE_ERROR,timer_read\r\n");
            return MTB_ML_RESULT_INFERENCE_ERROR;
        }

        uint64_t elapsed = now - epoch;

        /* Admit requests whose synthetic arrival time has passed. */
        while (next_arrival < EDGESHIFT_REQUEST_COUNT &&
               (uint64_t)edgeshift_arrivals[next_arrival] <= elapsed)
        {
            if (queued == EDGESHIFT_QUEUE_CAPACITY)
            {
                printf("EDGESHIFT_QUEUE_ERROR,queue_full\r\n");
                return MTB_ML_RESULT_INFERENCE_ERROR;
            }

            queue[tail] = next_arrival;
            next_arrival++;
            tail = (tail + 1u) % EDGESHIFT_QUEUE_CAPACITY;
            queued++;
        }

        if (queued == 0u)
        {
            continue;
        }

        uint32_t id = queue[head];
        head = (head + 1u) % EDGESHIFT_QUEUE_CAPACITY;
        queued--;

        edgeshift_request_t *request = &requests[id];

        if (elapsed > UINT32_MAX)
        {
            printf("EDGESHIFT_QUEUE_ERROR,timestamp_overflow\r\n");
            return MTB_ML_RESULT_INFERENCE_ERROR;
        }

        request->start = (uint32_t)elapsed;

        /* Select one of the existing model validation inputs. */
        const MTB_ML_DATA_T *sample =
            input_base + id * (uint32_t)file_input_size;

        for (int input_idx = 0;
             input_idx < model_obj->input_count;
             input_idx++)
        {
            MTB_ML_DATA_T *tensor_data =
                (MTB_ML_DATA_T *)(
                    (const uint8_t *)sample +
                    model_obj->inputs[input_idx].concat_offset_bytes);

            result = mtb_ml_model_inputs(
                model_obj,
                tensor_data,
                input_idx);

            if (result != MTB_ML_RESULT_SUCCESS)
            {
                printf("EDGESHIFT_QUEUE_ERROR,input_failed\r\n");
                return result;
            }
        }

        /* Execute the real ML model. */
        result = mtb_ml_model_invoke(model_obj);

        if (result != MTB_ML_RESULT_SUCCESS)
        {
            printf("EDGESHIFT_QUEUE_ERROR,inference_failed\r\n");
            return result;
        }

        result = mtb_ml_model_load_output(
            model_obj,
            &result_buffer);

        if (result != MTB_ML_RESULT_SUCCESS)
        {
            printf("EDGESHIFT_QUEUE_ERROR,output_failed\r\n");
            return result;
        }

        if (elapsed_timer_get_tick(&finish_tick) != 0 ||
            finish_tick < epoch ||
            finish_tick - epoch > UINT32_MAX)
        {
            printf("EDGESHIFT_QUEUE_ERROR,finish_timer\r\n");
            return MTB_ML_RESULT_INFERENCE_ERROR;
        }

        request->finish = (uint32_t)(finish_tick - epoch);
        request->result = (uint32_t)result;
        request->met =
            (request->finish <= request->deadline) ? 1u : 0u;

        met_count += request->met;
        completed++;
    }

    /* Defer UART logging until all requests have finished. */
    printf("\r\nEDGESHIFT_QUEUE_BEGIN\r\n");
    printf("EDGESHIFT_QUEUE_MODE,FIFO,REAL_INFERENCE\r\n");

    for (uint32_t i = 0u; i < EDGESHIFT_REQUEST_COUNT; i++)
    {
        const edgeshift_request_t *r = &requests[i];

        printf(
            "QUEUE,id=%u,arrival=%u,deadline=%u,"
            "start=%u,finish=%u,wait=%u,met=%u,result=%u\r\n",
            (unsigned int)r->id,
            (unsigned int)r->arrival,
            (unsigned int)r->deadline,
            (unsigned int)r->start,
            (unsigned int)r->finish,
            (unsigned int)(r->start - r->arrival),
            (unsigned int)r->met,
            (unsigned int)r->result);
    }

    printf(
        "EDGESHIFT_QUEUE_END,completed=%u,met=%u,missed=%u\r\n",
        (unsigned int)completed,
        (unsigned int)met_count,
        (unsigned int)(completed - met_count));

    return CY_RSLT_SUCCESS;
}

#endif /* !RNN_STREAMING */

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
            sizeof(*x_file_header));

    output_reference =
        (MTB_ML_DATA_T *)MTB_ML_MODEL_Y_DATA_BIN(MODEL_NAME);

    num_loop = x_file_header->num_of_samples;
    file_input_size = x_file_header->input_size;

#if defined(RNN_STREAMING)

    model_obj->recurrent_ts_size =
        x_file_header->recurrent_ts_size;

    if (model_obj->recurrent_ts_size <= 0)
    {
        printf(
            "This is not a RNN model (%d). "
            "Set NN_RNN_MODEL to NO in Makefile.\r\n",
            model_obj->recurrent_ts_size);

        return MTB_ML_RESULT_MISMATCH_DATA_TYPE;
    }

    if ((file_input_size / model_obj->recurrent_ts_size)
        != model_input_size)
    {
        printf(
            "Data size error, file input size=%d, "
            "model input size=%d recurrent time series size=%d\r\n",
            file_input_size,
            model_input_size,
            model_obj->recurrent_ts_size);

        return MTB_ML_RESULT_MISMATCH_DATA_TYPE;
    }

    MTB_ML_DATA_T *input_slice =
        (MTB_ML_DATA_T *)malloc(
            model_input_size * model_obj->input_type_size);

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
            model_input_size);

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
        (float *)malloc(max_output_elements * sizeof(float));

    ref_float_buffer =
        (float *)malloc(max_output_elements * sizeof(float));

    correct_result =
        (uint32_t *)calloc(output_count, sizeof(uint32_t));

    mae_sum =
        (float *)calloc(output_count, sizeof(float));

    mae_max =
        (float *)calloc(output_count, sizeof(float));

    if ((output_float_buffer == NULL) ||
        (ref_float_buffer == NULL) ||
        (correct_result == NULL) ||
        (mae_sum == NULL) ||
        (mae_max == NULL))
    {
        printf("Failed to allocate validation buffers\r\n");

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

    for (uint32_t j = 0; j < num_loop; j++)
    {
#if defined(RNN_STREAMING)

        result = mtb_ml_model_rnn_reset_all_parameters(model_obj);

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            printf("ERROR: failed to reset model parameters\r\n");
            goto cleanup;
        }

        for (int i = 0;
             i < model_obj->recurrent_ts_size;
             i++)
        {
            for (int z = 0; z < model_input_size; z++)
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
                            .concat_offset_bytes);

                result = mtb_ml_model_inputs(
                    model_obj,
                    input_tensor_data,
                    input_idx);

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
                        .concat_offset_bytes);

            result = mtb_ml_model_inputs(
                model_obj,
                input_tensor_data,
                input_idx);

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
            &result_buffer);

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            goto cleanup;
        }

        for (int i = 0; i < output_count; i++)
        {
            int elements =
                (int)model_obj->outputs[i].elements;

            result = mtb_ml_utils_model_dequantize_tensor(
                model_obj,
                i,
                output_float_buffer,
                (size_t)elements);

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
                model_obj->output_type_size);

            int res_max_idx =
                mtb_ml_utils_find_max_flt(
                    output_float_buffer,
                    elements);

            int ref_max_idx =
                mtb_ml_utils_find_max_flt(
                    ref_float_buffer,
                    elements);

            if (res_max_idx == ref_max_idx)
            {
                correct_result[i]++;
            }

            float mae_current = calculate_mae(
                output_float_buffer,
                ref_float_buffer,
                elements);

            if (CALCULATE_MAE_ERROR == mae_current)
            {
                printf(
                    "Invalid arguments passed to calculate_mae\r\n");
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

    mtb_ml_model_profile_log(model_obj);

    printf("***************************************************\r\n");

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
            (int)num_loop);

        printf("  Average Mean Absolute Error: %.8f\r\n", mae_avg);
        printf("  Maximum Mean Absolute Error: %.8f\r\n", mae_max[i]);

        if (i < output_count - 1)
        {
            printf("\r\n");
        }
    }

    printf("***************************************************\r\n");

#if !defined(RNN_STREAMING)

    result = edgeshift_run_queue_demo(
        x_file_header,
        file_input_size);

    if (result != CY_RSLT_SUCCESS)
    {
        goto cleanup;
    }

#endif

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

/* Preserve the original data-streaming mode. */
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
            (unsigned long)result);

        return result;
    }

    MTB_ML_DATA_T *rx_buf =
        (MTB_ML_DATA_T *)malloc(
            iface->input_size * model_obj->input_type_size);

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

#endif

    for (int i = 0; i < num_of_inferences; i++)
    {
#if defined(RNN_STREAMING)
        if ((i % model_obj->recurrent_ts_size) == 0)
#endif
        {
            result = mtb_ml_model_rnn_reset_all_parameters(
                model_obj);
        }

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            printf("ERROR: failed to reset model parameters\r\n");
            free(rx_buf);
            return MTB_ML_RESULT_INFERENCE_ERROR;
        }

        result = mtb_ml_stream_input_data(
            iface,
            rx_buf,
            rx_timeout_ms);

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            printf(
                "ERROR: Failed to receive input data from host.\r\n");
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
                        .concat_offset_bytes);

            result = mtb_ml_model_inputs(
                model_obj,
                input_tensor_data,
                input_idx);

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
            &result_buffer);

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            free(rx_buf);
            return result;
        }

#if defined(RNN_STREAMING)
        if (((i + 1) % model_obj->recurrent_ts_size) == 0)
#endif
        {
            result = mtb_ml_stream_output_data(
                iface,
                result_buffer,
                tx_timeout_ms);
        }

        if (MTB_ML_RESULT_SUCCESS != result)
        {
            printf(
                "ERROR: Failed to send output data to host\r\n");
            free(rx_buf);
            return MTB_ML_RESULT_COMM_ERROR;
        }
    }

    free(rx_buf);

    result = mtb_ml_model_profile_log(model_obj);

    if (MTB_ML_RESULT_SUCCESS != result)
    {
        printf("ERROR: Failed to generate profile log.\r\n");
        return MTB_ML_RESULT_BAD_MODEL;
    }

    return mtb_ml_inform_host_done(
        iface,
        DEFAULT_TIMEOUT_MS);
}

#endif /* USE_STREAM_DATA */

/* End of file */
