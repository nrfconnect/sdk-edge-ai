#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

cmake_minimum_required(VERSION 3.20.0)

find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(test_model_ota_axon_model)

include(${ZEPHYR_EDGE_AI_MODULE_DIR}/lib/model_ota/cmake/backends/axon.cmake)

model_ota_axon_model(
  TARGET okay_nordic
  HEADER ${ZEPHYR_EDGE_AI_MODULE_DIR}/tests/axon/compiled_models/nrf_axon_model_okay_nordic_.h
  PARTITION_NODELABEL model_okay_nordic_storage
  VERSION 1.2.3
  NAME okay_nordic_v1
  UUID_VID nordicsemi.com
  UUID_CID edgeai_model_ota_test_model
)

target_sources(app PRIVATE src/main.c)
