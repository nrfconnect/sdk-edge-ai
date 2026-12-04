#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

cmake_minimum_required(VERSION 3.20.0)

find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(test_model_ota_axon_binding_table)

include(${ZEPHYR_EDGE_AI_MODULE_DIR}/lib/model_ota/cmake/slot.cmake)
include(${ZEPHYR_EDGE_AI_MODULE_DIR}/lib/model_ota/cmake/backends/axon.cmake)
include(${ZEPHYR_EDGE_AI_MODULE_DIR}/lib/model_ota/cmake/context.cmake)

set(MODEL_HEADER
    ${ZEPHYR_EDGE_AI_MODULE_DIR}/tests/axon/compiled_models/nrf_axon_model_okay_nordic_.h)
get_filename_component(MODEL_HEADER_NAME ${MODEL_HEADER} NAME)
set(WORK_DIR ${CMAKE_CURRENT_BINARY_DIR}/model_ota/okay_nordic)
file(MAKE_DIRECTORY ${WORK_DIR})

model_ota_axon_add_probe(OUT_OBJ PROBE_OBJ WORK_DIR ${WORK_DIR} HEADER ${MODEL_HEADER})
model_ota_axon_inspect(
  TARGET okay_nordic
  PROBE ${PROBE_OBJ}
  HEADER_NAME ${MODEL_HEADER_NAME}
  WORK_DIR ${WORK_DIR}
)

model_ota_add_slot_library(
  TARGET okay_nordic
  SOURCE ${MODEL_OTA_AXON_SLOT_SRC}
  PARTITION_NODELABEL model_okay_nordic_storage
  INCLUDES ${WORK_DIR}
  DEPENDS model_ota_axon_metadata_okay_nordic
)
model_ota_axon_add_app_stub(TARGET okay_nordic WORK_DIR ${WORK_DIR})
model_ota_axon_add_binding_table(
  WORK_DIR ${CMAKE_CURRENT_BINARY_DIR}/model_ota
  MODEL_METADATA ${okay_nordic_AXON_MODEL_METADATA}
  DEPENDS model_ota_axon_metadata_okay_nordic
)

# The context export reads the binding table back from zephyr.elf, so it fails the build if the
# table does not match the model metadata.
model_ota_context_add_slot(
  TARGET okay_nordic
  FLAVOR direct_axon
  PARTITION_NODELABEL model_okay_nordic_storage
  WORK_DIR ${WORK_DIR}
  MODEL_METADATA ${okay_nordic_AXON_MODEL_METADATA}
)
model_ota_export_context()

target_sources(app PRIVATE src/main.c)
target_include_directories(app PRIVATE ${MODEL_OTA_LIB_DIR}/include ${WORK_DIR})
add_dependencies(app model_ota_axon_metadata_okay_nordic)
