#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

# Firmware model OTA context, for building model images out of tree:
#   model_ota_context_add_slot()
#   model_ota_export_context()
#   model_ota_released_context()
#   model_ota_block_app_build()

include_guard(GLOBAL)

include(${CMAKE_CURRENT_LIST_DIR}/common.cmake)

set(MODEL_OTA_SLOT_CONTEXT_EXPORT ${MODEL_OTA_TOOLS_DIR}/export_slot_context.py)
set(MODEL_OTA_CONTEXT_EXPORT ${MODEL_OTA_TOOLS_DIR}/export_model_ota_context.py)
set(MODEL_OTA_CONTEXT_OUTPUT ${CMAKE_BINARY_DIR}/model_ota/model_ota_context.json)

#
# Export the context of one model slot and register it for model_ota_context.json.
#
# Sets <id>_CONTEXT_SLOT_JSON in the caller's scope to the generated file path.
#
# Usage:
#   model_ota_context_add_slot(TARGET <id> FLAVOR <flavor> PARTITION_NODELABEL <label>
#                              WORK_DIR <dir> [MODEL_METADATA <file>])
#
# TARGET <id>                  : Model slot ID, the TARGET of model_ota_add_slot_library()
# FLAVOR <flavor>              : Model flavor
# PARTITION_NODELABEL <label>  : Devicetree node label of the model partition of the model slot
# WORK_DIR <dir>               : Output directory for the slot context JSON
# MODEL_METADATA <file>        : <id>_AXON_MODEL_METADATA from model_ota_axon_inspect(), Axon only
#
function(model_ota_context_add_slot)
  set(oneValueArgs TARGET FLAVOR PARTITION_NODELABEL WORK_DIR MODEL_METADATA)
  cmake_parse_arguments(CS "" "${oneValueArgs}" "" ${ARGN})

  zephyr_check_no_arguments(model_ota_context_add_slot ${CS_UNPARSED_ARGUMENTS})
  zephyr_check_arguments_required_all(model_ota_context_add_slot CS
                                      TARGET FLAVOR PARTITION_NODELABEL WORK_DIR)

  if(CS_FLAVOR STREQUAL "direct_axon" AND NOT CS_MODEL_METADATA)
    message(FATAL_ERROR "model_ota_context_add_slot(${CS_TARGET}): Axon slots need MODEL_METADATA")
  endif()

  dt_nodelabel(node NODELABEL ${CS_PARTITION_NODELABEL} REQUIRED)
  dt_reg_addr(addr PATH ${node})
  dt_reg_size(size PATH ${node})
  math(EXPR addr "${addr}")
  math(EXPR size "${size}")

  set(slot_lib model_ota_slot_${CS_TARGET})
  set(slot_obj $<TARGET_OBJECTS:${slot_lib}>)
  set(slot_json ${CS_WORK_DIR}/context_slot.json)
  set(slot_cmd
    ${PYTHON_EXECUTABLE} ${MODEL_OTA_SLOT_CONTEXT_EXPORT}
    --slot-obj ${slot_obj}
    --target ${CS_TARGET}
    --flavor ${CS_FLAVOR}
    --partition-nodelabel ${CS_PARTITION_NODELABEL}
    --partition-addr ${addr}
    --partition-size ${size}
    --model-image-offset ${MODEL_OTA_IMAGE_OFFSET}
    --output ${slot_json}
  )
  if(CS_MODEL_METADATA)
    list(APPEND slot_cmd --model-metadata ${CS_MODEL_METADATA})
  endif()

  add_custom_command(
    OUTPUT ${slot_json}
    COMMAND ${slot_cmd}
    DEPENDS ${slot_lib} ${slot_obj} ${CS_MODEL_METADATA} ${MODEL_OTA_SLOT_CONTEXT_EXPORT}
            ${MODEL_OTA_TOOLS_DIR}/helpers.py ${MODEL_OTA_TOOLS_DIR}/elf_symbols.py
    COMMAND_EXPAND_LISTS
    COMMENT "Exporting model OTA slot context (${CS_TARGET})"
    VERBATIM
  )

  set_property(GLOBAL APPEND PROPERTY model_ota_context_slot_jsons ${slot_json})
  set(${CS_TARGET}_CONTEXT_SLOT_JSON ${slot_json} PARENT_SCOPE)
endfunction()

#
# Export model_ota_context.json from the slot contexts of model_ota_context_add_slot(), after the
# firmware links. Call once, after every slot.
#
# Usage:
#   model_ota_export_context()
#
function(model_ota_export_context)
  zephyr_check_no_arguments(model_ota_export_context ${ARGN})

  get_property(slot_jsons GLOBAL PROPERTY model_ota_context_slot_jsons)
  if(NOT slot_jsons)
    message(FATAL_ERROR "model_ota_export_context(): no slots registered")
  endif()

  set(zephyr_elf ${ZEPHYR_BINARY_DIR}/${KERNEL_ELF_NAME})

  set(export_cmd
    ${PYTHON_EXECUTABLE} ${MODEL_OTA_CONTEXT_EXPORT}
    --elf ${zephyr_elf}
    --output ${MODEL_OTA_CONTEXT_OUTPUT}
  )
  if(CONFIG_NRF_AXON)
    list(APPEND export_cmd
      --interlayer-buffer-size ${CONFIG_NRF_AXON_INTERLAYER_BUFFER_SIZE}
      --psum-buffer-size ${CONFIG_NRF_AXON_PSUM_BUFFER_SIZE}
    )
  endif()
  foreach(slot_json ${slot_jsons})
    list(APPEND export_cmd --slot-context ${slot_json})
  endforeach()

  add_custom_command(
    OUTPUT ${MODEL_OTA_CONTEXT_OUTPUT}
    COMMAND ${export_cmd}
    DEPENDS ${zephyr_elf} ${slot_jsons}
            ${MODEL_OTA_CONTEXT_EXPORT} ${MODEL_OTA_TOOLS_DIR}/helpers.py
            ${MODEL_OTA_TOOLS_DIR}/elf_symbols.py ${MODEL_OTA_TOOLS_DIR}/model_contract.py
    COMMENT "Exporting model OTA firmware context"
    VERBATIM
  )
  add_custom_target(model_ota_context ALL DEPENDS ${MODEL_OTA_CONTEXT_OUTPUT})
  add_dependencies(model_ota_context zephyr_final)
endfunction()

#
# Get the firmware context of a model-only build, MODEL_OTA_RELEASED_CONTEXT.
#
# Usage:
#   model_ota_released_context(<var>)
#
# <var>  : Return variable for the path of MODEL_OTA_RELEASED_CONTEXT, empty when it is not set
#
function(model_ota_released_context OUT_VAR)
  zephyr_get(MODEL_OTA_RELEASED_CONTEXT)
  if(MODEL_OTA_RELEASED_CONTEXT AND NOT EXISTS "${MODEL_OTA_RELEASED_CONTEXT}")
    message(FATAL_ERROR "MODEL_OTA_RELEASED_CONTEXT not found: ${MODEL_OTA_RELEASED_CONTEXT}")
  endif()
  set(${OUT_VAR} "${MODEL_OTA_RELEASED_CONTEXT}" PARENT_SCOPE)
endfunction()

#
# Make the application build fail with a hint to build a model image target instead, for build
# trees that only build model images.
#
# Usage:
#   model_ota_block_app_build()
#
function(model_ota_block_app_build)
  zephyr_check_no_arguments(model_ota_block_app_build ${ARGN})

  add_custom_target(model_ota_app_build_blocked
    COMMAND ${CMAKE_COMMAND} -E echo
            "MODEL_OTA_RELEASED_CONTEXT is set: this build tree only produces model images;"
            "build one with 'west build -d <build dir> --domain <app>"
            "-t model_ota_signed_image_<slot>'"
    COMMAND ${CMAKE_COMMAND} -E false
    VERBATIM
  )
  add_dependencies(app model_ota_app_build_blocked)
endfunction()
