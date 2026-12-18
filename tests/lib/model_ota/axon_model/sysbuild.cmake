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

# Model update image (okay_nordic_v2), rebuilt out of tree in <build>/model_v2 against the context
# this build exports. The rebuild tree runs this file too, so it skips this.
zephyr_get(MODEL_OTA_RELEASED_CONTEXT)
if(NOT MODEL_OTA_RELEASED_CONTEXT)
  ExternalProject_Get_Property(${DEFAULT_IMAGE} BINARY_DIR)

  set(v2_board ${BOARD})
  if(DEFINED BOARD_REVISION)
    string(APPEND v2_board "@${BOARD_REVISION}")
  endif()
  string(APPEND v2_board "/${BOARD_QUALIFIERS}")

  ExternalProject_Add(model_okay_nordic_v2
    SOURCE_DIR ${ZEPHYR_BASE}/share/sysbuild
    BINARY_DIR ${CMAKE_BINARY_DIR}/model_v2
    CMAKE_ARGS
      -DBOARD=${v2_board}
      -DAPP_DIR=${APP_DIR}
      -DMODEL_OTA_RELEASED_CONTEXT=${BINARY_DIR}/model_ota/model_ota_context.json
    CMAKE_CACHE_ARGS
      -DEXTRA_CONF_FILE:STRING=$CACHE{EXTRA_CONF_FILE}
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR>/${DEFAULT_IMAGE}
                  --target model_ota_signed_image_okay_nordic
    INSTALL_COMMAND ""
    BUILD_ALWAYS True
    USES_TERMINAL_CONFIGURE True
    USES_TERMINAL_BUILD True
  )
  # Not DEPENDS: that would reconfigure on every build, as sysbuild always rebuilds the app.
  add_dependencies(model_okay_nordic_v2 ${DEFAULT_IMAGE})
endif()
