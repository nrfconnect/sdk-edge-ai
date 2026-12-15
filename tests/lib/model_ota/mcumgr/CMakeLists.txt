#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

cmake_minimum_required(VERSION 3.20.0)

find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(test_model_ota_mcumgr)

target_sources(app PRIVATE
  src/main.c
  # MODEL_OTA_GUARDED_IMAGE_DEFINE defines one entry per source file.
  src/guarded_image_first.c
  src/guarded_image_second.c
  # Built directly, without CONFIG_MODEL_OTA_MCUMGR, so the test can fake the guard.
  ${ZEPHYR_EDGE_AI_MODULE_DIR}/lib/model_ota/guard/model_ota_mcumgr.c
)
target_compile_definitions(app PRIVATE CONFIG_MODEL_OTA_MCUMGR_DRAIN_RETRY_WINDOW_MS=1000)
target_include_directories(app PRIVATE ${ZEPHYR_EDGE_AI_MODULE_DIR}/lib/model_ota/include)
# img_mgmt.h includes the MCUboot bootutil headers.
target_link_libraries(app PRIVATE MCUBOOT_BOOTUTIL)
