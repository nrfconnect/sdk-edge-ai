#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

cmake_minimum_required(VERSION 3.20.0)

find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(test_model_ota_guarded_image)

include(${ZEPHYR_EDGE_AI_MODULE_DIR}/lib/model_ota/cmake/slot.cmake)
include(${ZEPHYR_EDGE_AI_MODULE_DIR}/lib/model_ota/cmake/backends/axon.cmake)

foreach(slot first second)
  model_ota_add_slot_library(
    TARGET ${slot}
    SOURCE ${MODEL_OTA_AXON_SLOT_SRC}
    PARTITION_NODELABEL model_${slot}_storage
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/../slot_library/slots/${slot}
  )
endforeach()

target_sources(app PRIVATE src/main.c)
target_include_directories(app PRIVATE ${ZEPHYR_EDGE_AI_MODULE_DIR}/lib/model_ota/include)
