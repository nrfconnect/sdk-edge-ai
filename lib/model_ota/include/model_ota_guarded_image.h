/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#ifndef MODEL_OTA_MODEL_OTA_GUARDED_IMAGE_H_
#define MODEL_OTA_MODEL_OTA_GUARDED_IMAGE_H_

/*
 * Linker-built table of the MCUboot images whose update must be coordinated with model access.
 * Each entry is defined in the static library of its model slot loader, so it is linked in only
 * when the firmware references that loader.
 */

#include <stdint.h>

#include <zephyr/sys/iterable_sections.h>

/** MCUboot image of one model slot. */
struct model_ota_guarded_image {
	/** MCUboot image index. */
	uint8_t image_index;
	/** Target name of the model slot. */
	const char *target_name;
};

/**
 * Add the MCUboot image @p image_idx of the model slot named @p name to the table.
 *
 * @p name must be a string literal.
 */
#define MODEL_OTA_GUARDED_IMAGE_DEFINE(image_idx, name)                                            \
	static const STRUCT_SECTION_ITERABLE(model_ota_guarded_image, model_ota_guarded_image) = { \
		.image_index = (image_idx),                                                        \
		.target_name = "" name,                                                            \
	}

#endif /* MODEL_OTA_MODEL_OTA_GUARDED_IMAGE_H_ */
