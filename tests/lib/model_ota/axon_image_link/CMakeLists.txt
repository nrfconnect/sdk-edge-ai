#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

cmake_minimum_required(VERSION 3.20.0)

find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(test_model_ota_axon_image_link)

include(${ZEPHYR_EDGE_AI_MODULE_DIR}/lib/model_ota/cmake/backends/axon.cmake)
include(${ZEPHYR_EDGE_AI_MODULE_DIR}/lib/model_ota/cmake/image.cmake)

set(MODEL_HEADER
    ${ZEPHYR_EDGE_AI_MODULE_DIR}/samples/axon/axon_low_power/src/generated/nrf_axon_model_okay_nordic.h)
get_filename_component(MODEL_HEADER_NAME ${MODEL_HEADER} NAME)
set(MODEL_NAME okay_nordic_v1)
set(WORK_DIR ${CMAKE_CURRENT_BINARY_DIR}/model_ota/okay_nordic)
file(MAKE_DIRECTORY ${WORK_DIR})

# Model metadata, as the firmware build would generate it.
model_ota_axon_add_probe(OUT_OBJ PROBE_OBJ WORK_DIR ${WORK_DIR} HEADER ${MODEL_HEADER})
model_ota_axon_inspect(
  TARGET okay_nordic
  PROBE ${PROBE_OBJ}
  HEADER_NAME ${MODEL_HEADER_NAME}
  WORK_DIR ${WORK_DIR}
)

# Image, linked against placeholder firmware bindings in bindings.ld.
set(BINDINGS_LD ${CMAKE_CURRENT_SOURCE_DIR}/bindings.ld)

model_ota_axon_add_image_header(
  TARGET okay_nordic
  WORK_DIR ${WORK_DIR}
  HEADER ${MODEL_HEADER}
  PARTITION_NODELABEL model_okay_nordic_storage
  VERSION 0x00010000
  NAME ${MODEL_NAME}
)
model_ota_add_image(
  TARGET okay_nordic
  OBJ_LIB model_ota_axon_image_header_okay_nordic
  PARTITION_NODELABEL model_okay_nordic_storage
  WORK_DIR ${WORK_DIR}
  LINK_SCRIPTS ${BINDINGS_LD}
)

target_sources(app PRIVATE src/main.c)
