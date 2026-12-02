/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

/*
 * Linker script of a model image, used by model_ota_add_image().
 *
 * The image is linked at its final flash address MODEL_IMAGE_LINK_ADDR, so every pointer in it is
 * an absolute flash address. The image header is the only garbage-collection root: everything in
 * the image must be reachable from it. Firmware symbols the image binds to are resolved by extra
 * linker scripts passed to model_ota_add_image().
 *
 * Symbols supplied with --defsym:
 *   MODEL_IMAGE_LINK_ADDR  Address of the model image header in the model partition
 *   MODEL_IMAGE_MAX_SIZE   Bytes available from MODEL_IMAGE_LINK_ADDR to the partition end
 */

OUTPUT_FORMAT("elf32-littlearm", "elf32-littlearm", "elf32-littlearm")
OUTPUT_ARCH(arm)

SECTIONS
{
	. = MODEL_IMAGE_LINK_ADDR;

	.model_image : {
		__model_image_start = .;
		KEEP(*(.model_image.header))
		*(.rodata)
		*(.rodata.*)
		__model_image_end = .;
	} = 0

	/*
	 * Every other allocated input section, whatever its name: code, writable data, or read-only
	 * data in a section not placed above. Matched by flag, so new section names cannot end up
	 * outside the image unnoticed. COMMON is not an input section and needs its own pattern.
	 */
	.model_image_unsupported (NOLOAD) : {
		INPUT_SECTION_FLAGS (SHF_ALLOC) *(*)
		*(COMMON)
	}
}

ASSERT(__model_image_start == MODEL_IMAGE_LINK_ADDR,
       "model image does not start at MODEL_IMAGE_LINK_ADDR")
ASSERT(SIZEOF(.model_image_unsupported) == 0,
       "model image contains sections other than .rodata; only read-only data is supported")
ASSERT(__model_image_end - __model_image_start <= MODEL_IMAGE_MAX_SIZE,
       "model image does not fit in the model partition")
