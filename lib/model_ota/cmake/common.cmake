#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

# Shared helpers for model_ota build steps.

include_guard(GLOBAL)

set(MODEL_OTA_TOOLS_DIR ${ZEPHYR_EDGE_AI_MODULE_DIR}/scripts/model_ota
    CACHE INTERNAL "edge-ai model_ota host tools")
set(MODEL_OTA_LIB_DIR ${ZEPHYR_EDGE_AI_MODULE_DIR}/lib/model_ota
    CACHE INTERNAL "edge-ai model_ota library sources")

# Size of the MCUboot header that precedes the model image in a model partition.
set(MODEL_OTA_IMAGE_OFFSET 32 CACHE INTERNAL "model_ota model image offset in the model partition")

# The application's own C flags, for compiling a throwaway probe translation unit with exactly the
# firmware's view of the headers and Kconfig.
function(model_ota_zephyr_c_compile_flags OUT_VAR)
  zephyr_get_include_directories_for_lang(C inc)
  zephyr_get_system_include_directories_for_lang(C sys)
  zephyr_get_compile_definitions_for_lang(C def)
  zephyr_get_compile_options_for_lang(C opt)
  set(${OUT_VAR} ${opt} ${inc} ${sys} ${def} PARENT_SCOPE)
endfunction()

# Check that VERSION is <major>.<minor>.<revision>, and set OUT_VAR to it in packed format.
function(model_ota_pack_version version out_var)
  if(NOT version MATCHES "^([0-9]+)\\.([0-9]+)\\.([0-9]+)$" OR
     CMAKE_MATCH_1 GREATER 255 OR CMAKE_MATCH_2 GREATER 255 OR CMAKE_MATCH_3 GREATER 65535)
    message(FATAL_ERROR "model_ota: version ${version} is not <major>.<minor>.<revision>")
  endif()
  math(EXPR packed "(${CMAKE_MATCH_1} << 24) | (${CMAKE_MATCH_2} << 16) | ${CMAKE_MATCH_3}"
       OUTPUT_FORMAT HEXADECIMAL)
  set(${out_var} ${packed} PARENT_SCOPE)
endfunction()
