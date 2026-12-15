#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

set(mcuboot_board_overlay ${CMAKE_CURRENT_LIST_DIR}/sysbuild/boards/mcuboot_${NORMALIZED_BOARD_TARGET}.overlay)
if(EXISTS ${mcuboot_board_overlay})
  add_overlay_dts(mcuboot ${mcuboot_board_overlay})
endif()

include(${ZEPHYR_NRF_MODULE_DIR}/sysbuild/image_flasher.cmake)

add_image_flasher(
  NAME model_okay_nordic
  HEX_FILE ${CMAKE_BINARY_DIR}/${DEFAULT_IMAGE}/model_ota/okay_nordic/model_image.signed.hex
  BASE_IMAGE ${DEFAULT_IMAGE}
)
sysbuild_add_dependencies(FLASH model_okay_nordic mcuboot ${DEFAULT_IMAGE})
