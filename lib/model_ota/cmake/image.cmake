#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

# Model image link and signing steps, shared by all backends:
#   model_ota_add_image()
#   model_ota_sign_image()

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

#
# Sign a model image linked by model_ota_add_image() as an MCUboot image for its model partition.
#
# imgtool prepends the MCUboot header (MODEL_OTA_IMAGE_OFFSET bytes) at the partition base, so the
# model image stays at the address it was linked at. The image is signed with
# CONFIG_MCUBOOT_SIGNATURE_KEY_FILE, the key of the application image, as an overwrite-only image
# fixed to the partition address.
#
# Creates the custom target model_ota_signed_image_<id> and sets <id>_SIGNED_IMAGE_BIN and
# <id>_SIGNED_IMAGE_HEX in the caller's scope to the generated file paths.
#
# Usage:
#   model_ota_sign_image(TARGET <id> PARTITION_NODELABEL <label> WORK_DIR <dir>
#                        VERSION <x.y.z[+build]> [UUID_VID <vid>] [UUID_CID <cid>])
#
# TARGET <id>                  : Model slot ID, as passed to model_ota_add_image()
# PARTITION_NODELABEL <label>  : Devicetree node label of the model partition of the model slot
# WORK_DIR <dir>               : Output directory for the signed image files
# VERSION <x.y.z[+build]>      : Model image version, written to the MCUboot header
# UUID_VID <vid>               : Vendor UUID, passed to imgtool --vid
# UUID_CID <cid>               : Image class UUID, passed to imgtool --cid
#
function(model_ota_sign_image)
  set(oneValueArgs TARGET PARTITION_NODELABEL WORK_DIR VERSION UUID_VID UUID_CID)
  cmake_parse_arguments(SI "" "${oneValueArgs}" "" ${ARGN})

  zephyr_check_no_arguments(model_ota_sign_image ${SI_UNPARSED_ARGUMENTS})
  zephyr_check_arguments_required_all(model_ota_sign_image SI
                                      TARGET PARTITION_NODELABEL WORK_DIR VERSION)

  set(image_bin ${${SI_TARGET}_IMAGE_BIN})
  if(NOT TARGET model_ota_image_${SI_TARGET} OR NOT image_bin)
    message(FATAL_ERROR "model_ota_sign_image(${SI_TARGET}): call model_ota_add_image() first")
  endif()
  if(NOT DEFINED IMGTOOL)
    message(FATAL_ERROR "model_ota_sign_image(${SI_TARGET}): imgtool not found")
  endif()
  if(CONFIG_MCUBOOT_HARDWARE_DOWNGRADE_PREVENTION)
    message(FATAL_ERROR "model_ota_sign_image(${SI_TARGET}): MCUboot hardware downgrade "
                        "prevention is not supported for model images")
  endif()

  # Same key resolution as the application image signing in nrf/cmake/sysbuild/image_signing.cmake.
  set(keyfile "${CONFIG_MCUBOOT_SIGNATURE_KEY_FILE}")
  string(CONFIGURE "${keyfile}" keyfile)
  if(keyfile AND NOT IS_ABSOLUTE "${keyfile}")
    set(keyfile "${WEST_TOPDIR}/${keyfile}")
  endif()
  if(NOT keyfile OR NOT EXISTS "${keyfile}")
    message(FATAL_ERROR "model_ota_sign_image(${SI_TARGET}): CONFIG_MCUBOOT_SIGNATURE_KEY_FILE "
                        "is not set or does not exist (${keyfile})")
  endif()

  dt_nodelabel(node NODELABEL ${SI_PARTITION_NODELABEL} REQUIRED)
  dt_reg_addr(addr PATH ${node})
  dt_reg_size(size PATH ${node})

  set(imgtool_args)
  if(CONFIG_MCUBOOT_BOOTLOADER_SIGNATURE_TYPE_PURE)
    list(APPEND imgtool_args --pure)
  elseif(CONFIG_MCUBOOT_BOOTLOADER_USES_SHA512)
    list(APPEND imgtool_args --sha 512)
  endif()
  if(SI_UUID_VID)
    list(APPEND imgtool_args --vid ${SI_UUID_VID})
  endif()
  if(SI_UUID_CID)
    list(APPEND imgtool_args --cid ${SI_UUID_CID})
  endif()

  set(imgtool_sign ${PYTHON_EXECUTABLE} ${IMGTOOL} sign
      --version ${SI_VERSION}
      --header-size ${MODEL_OTA_IMAGE_OFFSET}
      --pad-header
      --slot-size ${size}
      --rom-fixed ${addr}
      --overwrite-only
      --align 1
      -k ${keyfile}
      ${imgtool_args})

  set(signed_bin ${SI_WORK_DIR}/model_image.signed.bin)
  set(signed_hex ${SI_WORK_DIR}/model_image.signed.hex)

  add_custom_command(
    OUTPUT ${signed_bin} ${signed_hex}
    COMMAND ${imgtool_sign} ${image_bin} ${signed_bin}
    COMMAND ${imgtool_sign} --hex-addr ${addr} ${image_bin} ${signed_hex}
    DEPENDS model_ota_image_${SI_TARGET} ${image_bin} ${keyfile}
    COMMENT "Signing model image (${SI_TARGET}) for MCUboot"
    VERBATIM
  )
  add_custom_target(model_ota_signed_image_${SI_TARGET} ALL
                    DEPENDS ${signed_bin} ${signed_hex})

  set(${SI_TARGET}_SIGNED_IMAGE_BIN ${signed_bin} PARENT_SCOPE)
  set(${SI_TARGET}_SIGNED_IMAGE_HEX ${signed_hex} PARENT_SCOPE)
endfunction()
