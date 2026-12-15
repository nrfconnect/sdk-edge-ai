/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

/*
 * The model image is built, signed and flashed by model_ota_axon_model(). MCUboot validates the
 * model as optional image 1 on boot and scrubs it if the signature check fails. Loading it checks
 * that the image is still in its partition and binds to this firmware.
 */

#include <zephyr/ztest.h>

#include <model_ota/model_ota_axon.h>
#include <model_ota/slots/okay_nordic.h>

MODEL_OTA_AXON_LOAD_DECL(okay_nordic);

ZTEST(model_ota_axon_model, test_load_model)
{
	const nrf_axon_nn_compiled_model_s *model;

	enum model_image_result res = model_ota_load_axon_okay_nordic(&model);

	zassert_equal(res, MODEL_IMAGE_OK);
	zassert_not_null(model);
}

ZTEST(model_ota_axon_model, test_load_null_out_model)
{
	enum model_image_result res = model_ota_load_axon_okay_nordic(NULL);

	zassert_equal(res, MODEL_IMAGE_ERR_INVALID_ARG);
}

ZTEST_SUITE(model_ota_axon_model, NULL, NULL, NULL, NULL, NULL);
