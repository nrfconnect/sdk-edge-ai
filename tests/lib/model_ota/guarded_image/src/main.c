/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#include <zephyr/devicetree.h>
#include <zephyr/ztest.h>

#include <model_ota/model_ota_axon.h>

#include "model_image_axon.h"
#include "model_ota_partition.h"
#include "model_ota_guarded_image.h"

/* CONFIG_MODEL_OTA_AXON is disabled, so the slot loaders link against this stub. */
enum model_image_result model_image_load_axon(const uint8_t *image_addr, size_t max_image_size,
					      const struct model_image_axon_expect *expect,
					      const nrf_axon_nn_compiled_model_s **out_model)
{
	ARG_UNUSED(image_addr);
	ARG_UNUSED(max_image_size);
	ARG_UNUSED(expect);
	ARG_UNUSED(out_model);

	return MODEL_IMAGE_ERR_INVALID_ARG;
}

/* A secondary slot is not the primary slot of any image. */
BUILD_ASSERT(MODEL_OTA_IMAGE_MATCH_COUNT(DT_NODELABEL(slot1_partition)) == 0);

static const struct model_ota_guarded_image *find_image(uint8_t image_index)
{
	STRUCT_SECTION_FOREACH(model_ota_guarded_image, image) {
		if (image->image_index == image_index) {
			return image;
		}
	}

	return NULL;
}

MODEL_OTA_AXON_LOAD_DECL(first);
MODEL_OTA_AXON_LOAD_DECL(second);

static void *setup(void)
{
	const nrf_axon_nn_compiled_model_s *model;

	/* A table entry is linked in only with its model slot loader. */
	(void)model_ota_load_axon_first(&model);
	(void)model_ota_load_axon_second(&model);

	return NULL;
}

ZTEST_SUITE(model_ota_guarded_image, NULL, setup, NULL, NULL, NULL);

/** @brief Each model slot loader adds one entry to the table. */
ZTEST(model_ota_guarded_image, test_one_entry_per_slot)
{
	size_t count;

	STRUCT_SECTION_COUNT(model_ota_guarded_image, &count);

	zassert_equal(count, 2);
}

/** @brief Each entry holds the MCUboot image index of its model partition. */
ZTEST(model_ota_guarded_image, test_entry_image_index)
{
	const struct model_ota_guarded_image *first = find_image(1);
	const struct model_ota_guarded_image *second = find_image(2);

	zassert_not_null(first);
	zassert_not_null(second);
	zassert_str_equal(first->target_name, "first");
	zassert_str_equal(second->target_name, "second");
	zassert_is_null(find_image(0));
}
