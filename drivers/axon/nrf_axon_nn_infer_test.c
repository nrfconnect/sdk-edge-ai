/*
 * Copyright (c) 2025 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include "drivers/axon/nrf_axon_nn_infer_test.h"
#include "axon/nrf_axon_platform.h"
#include "axon/nrf_axon_logging.h"
#if NRF_AXON_SIMULATION
# include "axon/nrf_axon_platform_simulator.h"
#endif

/* set this to 0 to skip full model vectors and only execute single layer models */
#define END_TO_END_INFERENCE_ENABLED 1

static void unpack_vector32(int32_t *unpacked, const int32_t *packed,
	const nrf_axon_nn_model_layer_dimensions_s *packed_dimensions,
	uint16_t unpacked_stride, uint16_t batch_cnt)
{
	uint16_t extra_stride =
		(unpacked_stride - (packed_dimensions->width * packed_dimensions->byte_width)) /
	packed_dimensions->byte_width;

	for (int ch_ndx = 0; ch_ndx < (packed_dimensions->channel_cnt * batch_cnt); ch_ndx++) {
		for (int height_ndx = 0; height_ndx < packed_dimensions->height; height_ndx++) {
			for (int width_ndx = 0; width_ndx < packed_dimensions->width; width_ndx++) {
				/* accumulate the mis-match count in result. */
				*unpacked = *packed;
				unpacked++;
				packed++;
			}
			/*
			 * expected_output is packed, outpout isn't, so advance the
			 * output_ndx past the padding space
			 */
			unpacked += extra_stride;
		}
	}
}

static void unpack_vector16(int16_t *unpacked, const int16_t *packed,
	const nrf_axon_nn_model_layer_dimensions_s *packed_dimensions,
	uint16_t unpacked_stride, uint16_t batch_cnt)
{
	uint16_t extra_stride = (unpacked_stride -
		(packed_dimensions->width * packed_dimensions->byte_width)) /
		packed_dimensions->byte_width;

	for (int ch_ndx = 0; ch_ndx < (packed_dimensions->channel_cnt * batch_cnt); ch_ndx++) {
		for (int height_ndx = 0; height_ndx < packed_dimensions->height; height_ndx++) {
			for (int width_ndx = 0; width_ndx < packed_dimensions->width; width_ndx++) {
				/* accumulate the mis-match count in result. */
				*unpacked = *packed;
				unpacked++;
				packed++;
			}
			/*
			 * expected_output is packed, output isn't,
			 * so advance the output_ndx past the padding space
			 */
			unpacked += extra_stride;
		}
	}
}

static void unpack_vector8(int8_t *unpacked, const int8_t *packed,
	const nrf_axon_nn_model_layer_dimensions_s *packed_dimensions,
	uint16_t unpacked_stride, uint16_t batch_cnt)
{
	uint16_t extra_stride = unpacked_stride -
		(packed_dimensions->width * packed_dimensions->byte_width);

	for (int ch_ndx = 0; ch_ndx < (packed_dimensions->channel_cnt * batch_cnt); ch_ndx++) {
		for (int height_ndx = 0; height_ndx < packed_dimensions->height; height_ndx++) {
			for (int width_ndx = 0; width_ndx < packed_dimensions->width; width_ndx++) {
				/* accumulate the mis-match count in result. */
				*unpacked = *packed;
				unpacked += packed_dimensions->byte_width;
				packed++;
			}
			/* expected_output is packed, outpout isn't, so advance the output_ndx
			 * past the padding space
			 */
			unpacked += extra_stride;
		}
	}
}

static void unpack_vector(void *unpacked, const void *packed,
	const nrf_axon_nn_model_layer_dimensions_s *packed_dimensions,
	uint16_t unpacked_stride, uint16_t batch_cnt)
{
	if ((unpacked == NULL) || (packed == NULL)) {
		return;
	}
	switch (packed_dimensions->byte_width) {
	case 1:
		unpack_vector8((int8_t *)unpacked, (int8_t *) packed,
			packed_dimensions, unpacked_stride, batch_cnt);
		break;
	case 2:
		unpack_vector16((int16_t *)unpacked, (int16_t *) packed,
			packed_dimensions, unpacked_stride, batch_cnt);
		break;
	case 4:
		unpack_vector32((int32_t *)unpacked, (int32_t *) packed,
			packed_dimensions, unpacked_stride, batch_cnt);
		break;
	default:
		return;
	}
}
#define CEIL4(number) ((((number)+3)>>2)<<2)

/**
 * compares one output vector to its expected output.
 * returns number of mismatches (0 on exact match).
 */
static int test_compare_1_output(const nrf_axon_nn_model_layer_dimensions_s *packed_dimensions,
	uint16_t output_stride, const int8_t *output,
	const int8_t *expected_output)
{
	int max_error = 0;
	int max_error_cnt = 0;
	int success_cnt = 0;
	uint16_t extra_stride = output_stride -
		packed_dimensions->width * packed_dimensions->byte_width;
	uint16_t batch_times_channel = packed_dimensions->batch_cnt *
		packed_dimensions->channel_cnt;
	int result = 0;

	for (int ch_ndx = 0; ch_ndx < batch_times_channel; ch_ndx++) {
		for (int height_ndx = 0; height_ndx < packed_dimensions->height; height_ndx++) {
			for (int width_ndx = 0; width_ndx < packed_dimensions->width; width_ndx++) {
				/* accumulate the mis-match count in result. */
				int32_t output_val;
				int32_t expected_val;

				switch (packed_dimensions->byte_width) {
				case 1:
					output_val = *(int8_t *)output;
					expected_val = *(int8_t *)expected_output;
					break;
				case 2:
					output_val = *(int16_t *)output;
					expected_val = *(int16_t *)expected_output;
					break;
				case 4:
					output_val = *(int32_t *)output;
					expected_val = *(int32_t *)expected_output;
					break;
				default:
					return 1;
				}

				int error = abs(output_val - expected_val);

				if (!error) {
					success_cnt++;
				} else {
					result++;
					/* if this was on of the 1st
					 * 15 errors, display its location.
					 */
					if (result < 15) {
						nrf_axon_platform_printf(
							"output mismatch: %d != %d @ch %d,"
							"row %d, col %d\n",
							output_val, expected_val, ch_ndx,
							height_ndx, width_ndx);
					}
					if (error > max_error) {
						max_error = error;
						max_error_cnt = 1;
					} else if (error == max_error) {
						max_error_cnt++;
					}
				}
				output += packed_dimensions->byte_width;
				expected_output += packed_dimensions->byte_width;
			}
			/* expected_output is packed, outpout isn't, so advance
			 * the output_ndx past the padding space
			 */
			output += extra_stride;
		}
	}
	/* all done, print the results */
	if (result) {
		nrf_axon_platform_printf(
			"output matched %d, mismatched %d, max error %d occurred %d times.\n",
			success_cnt, result, max_error, max_error_cnt);
	} else {
		nrf_axon_platform_printf("output bit exact!\n");
	}
	return result;
}

/*
* Compares the potentially unpacked output to the packed expected_output.
* Handles multiple outputs.
* Returns the number of mismatches.
*/
static int test_compare_results(const nrf_axon_nn_compiled_model_s *compiled_model,
	const int8_t *packed_output, const int8_t **expected_output_list)
{
	int result = 0;
	uint16_t output_stride;
	const nrf_axon_nn_model_layer_dimensions_s *output_dimensions;
	const int8_t *output;
	uint16_t batch_cnt;

	for (int output_ndx = 0; output_ndx < compiled_model->output_cnt;
			output_ndx++) {
		output_stride = compiled_model->outputs[output_ndx].stride;
		output_dimensions = &compiled_model->outputs[output_ndx].dimensions;
		output = compiled_model->outputs[output_ndx].ptr;
		batch_cnt = compiled_model->outputs[output_ndx].dimensions.batch_cnt;
		if (NULL != packed_output) {
			/* packed output */
			output_stride = output_dimensions->byte_width * output_dimensions->width;
			output = packed_output +
				nrf_axon_nn_offset_to_output_ndx(compiled_model, output_ndx);
		}
		result += test_compare_1_output(output_dimensions, output_stride,
			output, expected_output_list[output_ndx]);
	}
	return result;
}

void nrf_axon_layer_model_results_to_buffer(
	nrf_axon_nn_compiled_model_layer_s * compiled_layer_model,
	int8_t *to_buffer)
{
	uint16_t row_width_in_bytes =
		compiled_layer_model->base.outputs[0].dimensions.byte_width *
		compiled_layer_model->base.outputs[0].dimensions.width;
	uint16_t channels_batchs = compiled_layer_model->base.outputs[0].dimensions.channel_cnt *
		compiled_layer_model->base.outputs[0].dimensions.batch_cnt;
	int8_t *from_buffer = compiled_layer_model->base.outputs[0].ptr;
	uint16_t output_height = compiled_layer_model->base.outputs[0].dimensions.height;

	for (uint16_t batch_ch_ndx = 0; batch_ch_ndx < channels_batchs; batch_ch_ndx++) {
		for (uint16_t height_ndx = 0; height_ndx < output_height; height_ndx++) {
			memcpy(to_buffer, from_buffer, row_width_in_bytes);
			from_buffer += compiled_layer_model->base.outputs[0].stride;
			to_buffer += row_width_in_bytes;
		}
	}

}

int nrf_axon_print_test_inference_results(const nrf_axon_nn_compiled_model_s *compiled_model,
	int8_t *output_ptr, uint32_t profiling_ticks)
{
	int label_ndx;
	const char *label;
	int32_t score;

	if (compiled_model->is_layer_model) {
		label_ndx = -1;
		label = "N/A";
	} else {
		label_ndx = nrf_axon_nn_get_classification(compiled_model,
		output_ptr, &label, &score);
		if (label == NULL) {
			label = "(null)";
		}
	}
	nrf_axon_platform_printf(
		"model %s inference: ndx %d, label %s, score %d, profiling ticks %u\n",
		compiled_model->model_name, label_ndx, label, score, profiling_ticks);
	return label_ndx;
}

/**
 * Runs an individual layer model generated by the compiler.
 * Injects the input(s) into the interlayer buffer because the input_buffer parameter to nrf_axon_nn_model_infer_sync
 * only supports a single external input which is by definition packed.
 *
 * Note: this function does not follow buffer access best practices; it accesses the output directly from
 * the interlayer buffer. However, it is understood that this is test code for testing individual layers,
 * and there are no other axon users.
 */
static int run_layer_test_vector(const nrf_axon_nn_compiled_model_s *compiled_model,
	const int8_t *packed_input, const int8_t *packed_input1,
	const int8_t *expected_output)
{
	/* Move the test vectors to their expected locations, unpacking if necessary.*/
	nrf_axon_platform_reserve_for_user();
	unpack_vector(compiled_model->inputs[0].ptr, packed_input,
		&compiled_model->inputs[0].dimensions, compiled_model->inputs[0].stride,
		compiled_model->inputs[0].dimensions.batch_cnt);
	unpack_vector(compiled_model->inputs[1].ptr, packed_input1,
		&compiled_model->inputs[1].dimensions, compiled_model->inputs[1].stride,
		compiled_model->inputs[1].dimensions.batch_cnt);

	/* do the inference. don't provide the input vector as it has already
	 * been transferred to the proper location
	 */
#if NRF_AXON_SIMULATION
	nrf_axon_simulator_perfmodel_enable();
	nrf_axon_simulator_perfmodel_init();
#endif
	uint32_t profiling_ticks = nrf_axon_platform_get_ticks();

	nrf_axon_platform_set_profiling_gpio();

	nrf_axon_result_e result = nrf_axon_nn_model_infer_sync(compiled_model, NULL, 0);

	nrf_axon_platform_clear_profiling_gpio();
	profiling_ticks = nrf_axon_platform_get_ticks() - profiling_ticks;
	if (result < 0) {
		return result;
	}
	if (test_compare_results(compiled_model, NULL, &expected_output) > 0) {
		result = NRF_AXON_RESULT_FAILURE;
	}
#if NRF_AXON_SIMULATION
	profiling_ticks = (uint32_t)nrf_axon_simulator_perfmodel_get_cycles();
	nrf_axon_simulator_perfmodel_disable();
#endif
	nrf_axon_platform_printf("profiling ticks %u\n", profiling_ticks);

	return result;
}

/**
 * This function accepts a complete model input that has a single, external input, and performs
 * a synchronous(blocking) inference.
 * This function only works for complete models that expect a single, packed external input vector.
 * Inner layer models are not supported.
 */
static int run_test_vector_sync(const nrf_axon_nn_compiled_model_s *compiled_model,
	const int8_t **expected_output_list)
{
	/* do the inference. don't provide the input vector as it has already
	 * been transferred to the proper location
	 */
	uint32_t profiling_ticks = nrf_axon_platform_get_ticks();

	nrf_axon_platform_set_profiling_gpio();

	/*
	 * Note: by supplying output_buffer == NULL the output results will remain in the
	 * interlayer buffer after the axon reservation is freed. This is safe as long as
	 * it is guaranteed that no other threads are using Axon. This test code can't
	 * guarantee that the locally declared output_buffer is sized properly for the output.
	 */

	/* use the output buffer provisioned by the compiler if available, otherwise
	 * leave output in the interlayer buffer.
	 */
	int8_t *packed_output_ptr = compiled_model->packed_output_buf != NULL ?
		compiled_model->packed_output_buf :
		NULL;
	nrf_axon_result_e result = nrf_axon_nn_model_infer_sync_multi_inputs(compiled_model,
		packed_output_ptr);

	/*
	 * inference is complete but cannot release axon until output has either been consumed
	 * or transferred to another buffer.
	 */
	nrf_axon_platform_clear_profiling_gpio();
#if NRF_AXON_SIMULATION
	profiling_ticks = (uint32_t) nrf_axon_simulator_perfmodel_get_cycles();
#else
	profiling_ticks = nrf_axon_platform_get_ticks() - profiling_ticks;
#endif

	if (result < 0) {
		return result;
	}

	/* returns the # of mismatches. */
	result = test_compare_results(compiled_model, packed_output_ptr, expected_output_list);
	nrf_axon_print_test_inference_results(compiled_model, packed_output_ptr, profiling_ticks);

	result = result != 0 ? NRF_AXON_RESULT_FAILURE : NRF_AXON_RESULT_SUCCESS;
	return result;
}

static void test_vector_async_inference_callback(nrf_axon_result_e result, void *callback_context)
{
	nrf_axon_platform_generate_user_event();
}

/**
 * This function accepts a complete model input that has a single external input,
 * and performs a non-blocking inference (even though it just stalls while waiting for a result),
 * and returns the inferred label index.
 * This function only works for complete models that expect a single, packed external input vector.
 * Inner layer models are not supported.
 *
 * In asynchronous mode the driver needs to copy the input to the interlayer buffer only when the
 * model is about to run so as to not corrupt any on-going axon operations. Similarly, the
 * output needs to be copied from the interlayer buffer at model completion before the next model
 * is run. By supplying output_buffer to nrf_axon_nn_model_infer_async(), the driver will populate
 * it with the output results.
 *
 * Note that the driver will start the next job in the queue before invoking the current job's
 * callback. So it isn't safe to retrieve the output in the callback function.
 */
static int run_test_vector_async(nrf_axon_nn_model_async_inference_wrapper_s *model_wrapper,
	const int8_t **expected_output_list)
{
	const nrf_axon_nn_compiled_model_s *compiled_model = model_wrapper->compiled_model;
	uint32_t profiling_ticks = nrf_axon_platform_get_ticks();

	nrf_axon_platform_set_profiling_gpio();
	/*
	 * set the input vector length to -1 to skip the length validation since we know
	 * the vector length is correct.
	 * We don't know a-priori if the local output buffer is sufficient to hold the output
	 * results. If it is, have the driver copy the output to it. This method guarantees
	 * that the output will not be overwritten by another inference if there are multiple
	 * users of axon.
	 */
	int8_t *packed_output_ptr = compiled_model->packed_output_buf != NULL ?
		compiled_model->packed_output_buf :
		NULL;

	nrf_axon_result_e result = nrf_axon_nn_model_infer_async_multi_inputs(model_wrapper,
		model_wrapper->compiled_model->input_vector_list, packed_output_ptr,
		test_vector_async_inference_callback, NULL);

	nrf_axon_platform_wait_for_user_event();

	nrf_axon_platform_clear_profiling_gpio();
	profiling_ticks = nrf_axon_platform_get_ticks() - profiling_ticks;
	if (result < 0) {
		return result;
	}

	if (test_compare_results(model_wrapper->compiled_model,
		packed_output_ptr, expected_output_list) > 0) {
		result = NRF_AXON_RESULT_FAILURE;
	}
#if NRF_AXON_SIMULATION
	profiling_ticks = (uint32_t)nrf_axon_simulator_perfmodel_get_cycles();
#endif
	/* get the label. */
	nrf_axon_print_test_inference_results(model_wrapper->compiled_model,
		packed_output_ptr, profiling_ticks);

	return result;
}

static int single_layer_model_infer(
	const nrf_axon_nn_compiled_model_s *this_full_model,
	const nrf_axon_nn_compiled_model_layer_s *this_1_layer_model,
	const nrf_axon_nn_model_test_info_s *test_vectors,
	uint32_t *test_case_ndx,
	uint32_t *test_pass_cnt,
	uint32_t *test_fail_cnt)
{
	int result = 0;

	/* make sure this layer is populated */
	if (this_1_layer_model == NULL) {
		return result;
	}
	/* layers are only supported in sync mode, so just validate them;
	 * don't need to bind them.
	 */
	result = nrf_axon_nn_model_validate(&this_1_layer_model->base);
	if (result < 0) {
		return result;
	}
	nrf_axon_platform_printf("\r\nTEST:\t%s\tSTART CASE NO\t%d\n",
		test_vectors->test_name, *test_case_ndx);
	nrf_axon_platform_printf("\nTest inference %s vector %d layer %d\n",
		this_1_layer_model->base.model_name, 0, this_1_layer_model->layer_ndx);

	const int8_t *packed_input = NULL;
	const int8_t *packed_input1 = NULL;

	if (this_1_layer_model->base.inputs[0].node_id < 0) {
		/*
		 * external input. Use the full-models address since a layer model
		 * might be offset from the start of the input (due to an unpack
		 * or split operation)
		 */
		int8_t model_input_ndx = -1 * (this_1_layer_model->base.inputs[0].node_id + 1);

		packed_input = test_vectors->full_model_input_vectors[model_input_ndx]
			+ (this_1_layer_model->base.inputs[0].ptr
			- this_full_model->inputs[0].ptr);
	} else {
		/* internal input.*/
		packed_input =
			test_vectors->layer_vectors[this_1_layer_model->base.inputs[0].node_id];
	}
	if (this_1_layer_model->base.input_cnt > 1) {
		if (this_1_layer_model->base.inputs[1].node_id < 0) {
			/**
			 * external input. Use the full-models address since a layer model
			 * might be offset from the start of the input (due to an unpack
			 * or split operation)
			 */
			int8_t model_input_ndx = -1 *
				(this_1_layer_model->base.inputs[1].node_id + 1);

			packed_input1 = test_vectors->full_model_input_vectors[model_input_ndx];
		} else {
			/* internal input.*/
			packed_input1 =
				test_vectors->layer_vectors[
				this_1_layer_model->base.inputs[1].node_id];
		}
	}

#if NRF_AXON_SIMULATION
	nrf_axon_simulator_perfmodel_init();
#endif

	if (run_layer_test_vector(&this_1_layer_model->base, packed_input,
		packed_input1,
		test_vectors->layer_vectors[this_1_layer_model->layer_ndx]) ==
		NRF_AXON_RESULT_SUCCESS) {
		nrf_axon_platform_printf("\r\nTEST:\t%s\tCASE NO\t%d\tRESULT:\t%s\n",
			test_vectors->test_name, *test_case_ndx, "PASS");
		(*test_pass_cnt)++;
	} else {
		nrf_axon_platform_printf("\r\nTEST:\t%s\tCASE NO\t%d\tRESULT:\t%s\n",
			test_vectors->test_name, *test_case_ndx, "FAIL");
		(*test_fail_cnt)++;
	}
	(*test_case_ndx)++;
	return result;
}

static int run_test_vectors_1_model(const nrf_axon_nn_compiled_model_s *this_full_model,
	const nrf_axon_nn_compiled_model_layer_s **compiled_1_layer_models,
	uint16_t model_layers_count,
	const nrf_axon_nn_model_test_info_s *test_vectors,
	uint32_t *test_case_ndx,
	uint32_t *test_pass_cnt,
	uint32_t *test_fail_cnt)
{
	static nrf_axon_nn_model_async_inference_wrapper_s the_model_wrapper;
	/* bind the full model for async operation since every other
	 * vector will be in async mode.
	 */
	int result = nrf_axon_nn_model_async_init(&the_model_wrapper, this_full_model);

	if (result < 0) {
		return result;
	}

	/* init the persistent variables 1 time only for the full vectors. */
	nrf_axon_nn_model_init_vars(this_full_model);

	/* 1st loop. Process compiled-in full model test vectors */

#if END_TO_END_INFERENCE_ENABLED
	/*
	 * Will alternate between async and sync inference,
	 * just to exercise both paths in this test.
	 */
	bool use_async_inference = false;
	const int8_t **this_model_expected_outputs =
		test_vectors->full_model_expected_output_vectors;
	for (int vector_ndx = 0; vector_ndx < test_vectors->full_model_vector_count;
		vector_ndx += this_full_model->input_cnt,
		use_async_inference = !use_async_inference) {
		nrf_axon_platform_printf("\r\nTEST:\t%s\tSTART CASE NO\t%d\n",
			test_vectors->test_name, *test_case_ndx);
		nrf_axon_platform_printf("Test inference %s vector %d FULL MODEL %s mode\n",
			this_full_model->model_name, vector_ndx,
			use_async_inference ? "async" : "sync");

#if NRF_AXON_SIMULATION
		if (vector_ndx == 0) {
			nrf_axon_simulator_perfmodel_enable();
			nrf_axon_simulator_perfmodel_init();
		} else {
			nrf_axon_simulator_perfmodel_disable();
		}
#endif

		memcpy(this_full_model->input_vector_list,
			&test_vectors->full_model_input_vectors[vector_ndx],
			this_full_model->input_cnt * sizeof(void *));

		if (use_async_inference) {
			result = run_test_vector_async(&the_model_wrapper,
				this_model_expected_outputs);
		} else {
			result = run_test_vector_sync(the_model_wrapper.compiled_model,
				this_model_expected_outputs);
		}
		this_model_expected_outputs += the_model_wrapper.compiled_model->output_cnt;

		if (result == NRF_AXON_RESULT_SUCCESS) {
			nrf_axon_platform_printf("\r\nTEST:\t%s\tCASE NO\t%d\tRESULT:\t%s\n",
				test_vectors->test_name, *test_case_ndx, "PASS");
			(*test_pass_cnt)++;
		} else {
			nrf_axon_platform_printf("\r\nTEST:\t%s\tCASE NO\t%d\tRESULT:\t%s\n",
				test_vectors->test_name, *test_case_ndx, "FAIL");
			(*test_fail_cnt)++;
		}
		(*test_case_ndx)++;
	} /* for loop to run the full model on all vectors */
#endif /* #if 1, block to disable full model inference. */

	/* next loop. process layer-by-layer models. */

	if ((model_layers_count == 0) || (compiled_1_layer_models == NULL)) {
		return result;
	}
	/* init the persistent variables 1 time only for the layers. */
	nrf_axon_nn_model_init_vars(this_full_model);
#if NRF_AXON_SIMULATION
	nrf_axon_simulator_perfmodel_enable();
#endif
	for (int layer_ndx = 0; layer_ndx < model_layers_count; layer_ndx++) {
		result = single_layer_model_infer(
			this_full_model,
			compiled_1_layer_models[layer_ndx],
			test_vectors,
			test_case_ndx, test_pass_cnt, test_fail_cnt);
		if (result < 0) {
			return result;
		}
	} /* for layer_ndx */
	return result;
}

int nrf_axon_nn_run_test_vectors(const nrf_axon_nn_compiled_model_s **compiled_full_models,
	const char *test_group_name, uint16_t models_count,
	const nrf_axon_nn_compiled_model_layer_s **compiled_1_layer_models[],
	uint16_t *model_layers_count,
	const nrf_axon_nn_model_test_info_s *test_vectors)
{
	const char *test_name;

	nrf_axon_platform_clear_profiling_gpio(); /* start in low position */

	if (test_group_name) {
		test_name = test_group_name;
	} else {
		test_name = test_vectors->test_name;
	}
	/* count the test cases */
	uint32_t test_case_cnt = 0;
	uint16_t model_ndx;

	for (model_ndx = 0; model_ndx < models_count; model_ndx++) {
		test_case_cnt += test_vectors[model_ndx].full_model_vector_count /
			compiled_full_models[model_ndx]->input_cnt;
		if (model_layers_count == NULL) {
			continue;
		}
		/* only count layers that have an associated model
		 * (ie, not persistent variable layers)
		 */
		for (int layer_ndx = 0; layer_ndx < model_layers_count[model_ndx]; layer_ndx++) {
			if (NULL != compiled_1_layer_models[model_ndx][layer_ndx]) {
				++test_case_cnt;
			}
		}
	}
	nrf_axon_platform_printf("\r\nTEST:\t%s\tCASE COUNT\t%d\n", test_name, test_case_cnt);

	uint32_t test_case_ndx = 0;
	uint32_t test_pass_cnt = 0;
	uint32_t test_fail_cnt = 0;

	for (model_ndx = 0; model_ndx < models_count; model_ndx++) {
		run_test_vectors_1_model(compiled_full_models[model_ndx],
			compiled_1_layer_models == NULL ? NULL : compiled_1_layer_models[model_ndx],
			model_layers_count == NULL ? 0 : model_layers_count[model_ndx],
			&test_vectors[model_ndx], &test_case_ndx, &test_pass_cnt, &test_fail_cnt);
	} /* outer loop through all th models */

	nrf_axon_platform_printf("\r\nTEST:\t%s\tCOMPLETE\tPASS COUNT\t%d\tFAIL COUNT\t%d\n",
	test_name, test_pass_cnt, test_fail_cnt);

	return 0;
}
/*
*/
void nrf_axon_nn_populate_model_test_info_s(
	nrf_axon_nn_model_test_info_s *the_struct,
	const char *test_name,
	const int8_t **full_model_input_vectors,
	const int8_t **full_model_expected_output_vectors,
	uint16_t full_model_vector_count,
	const int8_t **layer_vectors,
	uint16_t layer_cnt)
{
	the_struct->test_name = test_name;
	the_struct->full_model_input_vectors = full_model_input_vectors;
	the_struct->full_model_expected_output_vectors = full_model_expected_output_vectors;
	the_struct->full_model_vector_count = full_model_vector_count;
	the_struct->layer_vectors = layer_vectors;
	the_struct->layer_cnt = layer_cnt;
}
