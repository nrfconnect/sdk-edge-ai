#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

# Model image link step, shared by all backends:
#   model_ota_add_image()

include_guard(GLOBAL)

include(${CMAKE_CURRENT_LIST_DIR}/common.cmake)

set(MODEL_OTA_IMAGE_LINKER_SCRIPT ${MODEL_OTA_LIB_DIR}/image/model_image.ld)

#
# Link the objects of a model image at its address in the model partition, and write the image as
# ELF, raw binary and Intel HEX.
#
# Creates the custom target model_ota_image_<id> and sets <id>_IMAGE_ELF, <id>_IMAGE_BIN and
# <id>_IMAGE_HEX in the caller's scope to the generated file paths.
#
# Usage:
#   model_ota_add_image(TARGET <id> OBJ_LIB <target> PARTITION_NODELABEL <label> WORK_DIR <dir>
#                       [LINK_SCRIPTS <script>...] [DEPENDS <file-or-target>...])
#
# TARGET <id>                  : Model slot ID
# OBJ_LIB <target>             : Object library with the image header and the model data
# PARTITION_NODELABEL <label>  : Devicetree node label of the model partition of the model slot
# WORK_DIR <dir>               : Output directory for the image files
# LINK_SCRIPTS <script>...     : Extra linker scripts, for example the firmware symbols the image
#                                binds to
# DEPENDS <file-or-target>...  : Extra dependencies of the link, such as generated LINK_SCRIPTS
#
function(model_ota_add_image)
  set(oneValueArgs TARGET OBJ_LIB PARTITION_NODELABEL WORK_DIR)
  set(multiValueArgs LINK_SCRIPTS DEPENDS)
  cmake_parse_arguments(IM "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  zephyr_check_no_arguments(model_ota_add_image ${IM_UNPARSED_ARGUMENTS})
  zephyr_check_arguments_required_all(model_ota_add_image IM
                                      TARGET OBJ_LIB PARTITION_NODELABEL WORK_DIR)

  dt_nodelabel(node NODELABEL ${IM_PARTITION_NODELABEL} REQUIRED)
  dt_reg_addr(addr PATH ${node})
  dt_reg_size(size PATH ${node})
  math(EXPR link_addr "${addr} + ${MODEL_OTA_IMAGE_OFFSET}" OUTPUT_FORMAT HEXADECIMAL)
  math(EXPR max_size "${size} - ${MODEL_OTA_IMAGE_OFFSET}" OUTPUT_FORMAT HEXADECIMAL)

  set(image_elf ${IM_WORK_DIR}/model_image.elf)
  set(image_map ${IM_WORK_DIR}/model_image.map)
  set(image_bin ${IM_WORK_DIR}/model_image.bin)
  set(image_hex ${IM_WORK_DIR}/model_image.hex)

  set(link_scripts)
  foreach(script ${IM_LINK_SCRIPTS})
    list(APPEND link_scripts -T ${script})
  endforeach()

  add_custom_command(
    OUTPUT ${image_elf} ${image_bin} ${image_hex}
    COMMAND ${CMAKE_C_COMPILER}
            -nostdlib -nostartfiles
            -Wl,--gc-sections
            -Wl,--defsym=MODEL_IMAGE_LINK_ADDR=${link_addr}
            -Wl,--defsym=MODEL_IMAGE_MAX_SIZE=${max_size}
            -T ${MODEL_OTA_IMAGE_LINKER_SCRIPT}
            ${link_scripts}
            -Wl,-Map=${image_map}
            -o ${image_elf}
            $<TARGET_OBJECTS:${IM_OBJ_LIB}>
    COMMAND ${CMAKE_OBJCOPY} -O binary -j .model_image ${image_elf} ${image_bin}
    COMMAND ${CMAKE_OBJCOPY} -O ihex -j .model_image ${image_elf} ${image_hex}
    DEPENDS ${IM_OBJ_LIB} $<TARGET_OBJECTS:${IM_OBJ_LIB}> ${MODEL_OTA_IMAGE_LINKER_SCRIPT}
            ${IM_LINK_SCRIPTS} ${IM_DEPENDS}
    BYPRODUCTS ${image_map}
    COMMAND_EXPAND_LISTS
    COMMENT "Linking model image (${IM_TARGET}) at ${link_addr}"
    VERBATIM
  )
  add_custom_target(model_ota_image_${IM_TARGET} ALL
                    DEPENDS ${image_elf} ${image_bin} ${image_hex})

  set(${IM_TARGET}_IMAGE_ELF ${image_elf} PARENT_SCOPE)
  set(${IM_TARGET}_IMAGE_BIN ${image_bin} PARENT_SCOPE)
  set(${IM_TARGET}_IMAGE_HEX ${image_hex} PARENT_SCOPE)
endfunction()
