/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#ifndef MODEL_OTA_MODEL_OTA_PARTITION_H_
#define MODEL_OTA_MODEL_OTA_PARTITION_H_

/*
 * Devicetree helpers that map a model partition to its MCUboot updateable image: the
 * nordic,mcuboot-image node whose primary slot (partitions[0]) is the model partition. The images
 * are searched in the images child node of the MCUboot stage that the model-ota-mcuboot alias
 * points to.
 */

#include <stdint.h>

#include <zephyr/devicetree.h>
#include <zephyr/sys/util.h>
#include <zephyr/toolchain.h>

#if DT_HAS_COMPAT_STATUS_OKAY(nordic_mcuboot)

/** MCUboot stage that updates the model images. */
#define MODEL_OTA_MCUBOOT_NODE DT_ALIAS(model_ota_mcuboot)

#if !DT_NODE_EXISTS(MODEL_OTA_MCUBOOT_NODE)
#error "Model OTA requires the model-ota-mcuboot devicetree alias"
#endif

#if !DT_NODE_HAS_COMPAT_STATUS(MODEL_OTA_MCUBOOT_NODE, nordic_mcuboot, okay)
#error "The model-ota-mcuboot alias must point to a okay nordic,mcuboot node"
#endif

#define MODEL_OTA_MCUBOOT_IMAGES_NODE DT_CHILD(MODEL_OTA_MCUBOOT_NODE, images)

#if !DT_NODE_EXISTS(MODEL_OTA_MCUBOOT_IMAGES_NODE)
#error "The model-ota-mcuboot node must have an images child node"
#endif

#define MODEL_OTA_IS_PRIMARY_SLOT_(image_node, part_node)                                          \
	DT_SAME_NODE(DT_PHANDLE_BY_IDX(image_node, partitions, 0), part_node)

#define MODEL_OTA_IMAGE_INDEX_TERM_(image_node, part_node)                                         \
	+COND_CODE_1(MODEL_OTA_IS_PRIMARY_SLOT_(image_node, part_node),                            \
		     (DT_PROP(image_node, image_index)), (0))

#define MODEL_OTA_IMAGE_MATCH_TERM_(image_node, part_node)                                         \
	+COND_CODE_1(MODEL_OTA_IS_PRIMARY_SLOT_(image_node, part_node), (1), (0))

/** MCUboot image index of the image whose primary slot is the partition @p part_node. */
#define MODEL_OTA_IMAGE_INDEX(part_node)                                                           \
	(0 DT_FOREACH_CHILD_STATUS_OKAY_VARGS(MODEL_OTA_MCUBOOT_IMAGES_NODE,                       \
					      MODEL_OTA_IMAGE_INDEX_TERM_, part_node))

/** Number of MCUboot images whose primary slot is the partition @p part_node. */
#define MODEL_OTA_IMAGE_MATCH_COUNT(part_node)                                                     \
	(0 DT_FOREACH_CHILD_STATUS_OKAY_VARGS(MODEL_OTA_MCUBOOT_IMAGES_NODE,                       \
					      MODEL_OTA_IMAGE_MATCH_TERM_, part_node))

/** Check that the partition @p part_node is the primary slot of one MCUboot model image. */
#define MODEL_OTA_IMAGE_INDEX_ASSERT(part_node, name)                                              \
	BUILD_ASSERT(MODEL_OTA_IMAGE_MATCH_COUNT(part_node) == 1,                                  \
		     name " must be the primary slot of exactly one model-ota-mcuboot image");     \
	BUILD_ASSERT(MODEL_OTA_IMAGE_INDEX(part_node) != 0,                                        \
		     name " must not use MCUboot image index 0, reserved for the application");    \
	BUILD_ASSERT(MODEL_OTA_IMAGE_INDEX(part_node) <= UINT8_MAX,                                \
		     name " has an MCUboot image index above 255")

#endif /* DT_HAS_COMPAT_STATUS_OKAY(nordic_mcuboot) */

#endif /* MODEL_OTA_MODEL_OTA_PARTITION_H_ */
