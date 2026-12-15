#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

zephyr_library_named(model_ota)
zephyr_library_include_directories(include)

zephyr_library_sources(loader/model_image_common.c)
zephyr_library_sources_ifdef(CONFIG_MODEL_OTA_AXON loader/model_image_axon.c)
zephyr_library_sources_ifdef(CONFIG_MODEL_OTA_GUARD guard/model_ota_guard.c)
zephyr_library_sources_ifdef(CONFIG_MODEL_OTA_MCUMGR guard/model_ota_mcumgr.c)
zephyr_library_link_libraries_ifdef(CONFIG_MODEL_OTA_MCUMGR MCUBOOT_BOOTUTIL)

zephyr_linker_sources(SECTIONS guard/model_ota_guarded_image.ld)
