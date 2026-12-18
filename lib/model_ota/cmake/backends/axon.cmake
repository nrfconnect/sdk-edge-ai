#
# Copyright (c) 2026 Nordic Semiconductor ASA
#
# SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
#

# Full pipeline of one Axon model slot, for applications:
#   model_ota_axon_model()
#
# Axon model metadata and firmware-side helpers the pipeline is built of. Use model_ota_axon_model()
# instead:
#   model_ota_axon_add_probe()
#   model_ota_axon_inspect()
#   model_ota_axon_add_app_stub()
#   model_ota_axon_add_binding_table()
#   model_ota_axon_add_image_header()
#   model_ota_axon_add_bindings()

include_guard(GLOBAL)

include(${CMAKE_CURRENT_LIST_DIR}/../common.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../slot.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../context.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../image.cmake)

set(MODEL_OTA_AXON_PROBE_SRC ${MODEL_OTA_LIB_DIR}/slot/axon/model_ota_axon_probe.c)
set(MODEL_OTA_AXON_SLOT_SRC ${MODEL_OTA_LIB_DIR}/slot/axon/model_ota_axon_slot.c)
set(MODEL_OTA_AXON_APP_STUB_SRC ${MODEL_OTA_LIB_DIR}/slot/axon/model_ota_axon_app_stub.c)
set(MODEL_OTA_AXON_BINDING_TABLE_SRC ${MODEL_OTA_LIB_DIR}/slot/axon/model_ota_axon_binding_table.S)
set(MODEL_OTA_AXON_IMAGE_HEADER_SRC ${MODEL_OTA_LIB_DIR}/image/axon/model_ota_axon_image_header.c)
set(MODEL_OTA_AXON_ELF ${MODEL_OTA_TOOLS_DIR}/axon_elf.py)
set(MODEL_OTA_AXON_BINDINGS_LD ${CMAKE_BINARY_DIR}/model_ota/axon_bindings.ld)

#
# Add one Axon model slot with every build step: the model metadata, the slot loader and storage
# in the firmware, and the model image linked against the bindings of this firmware and signed
# for MCUboot.
#
# Adds the public header model_ota/slots/<id>.h to the Zephyr include path. The signed image is
# model_ota/<id>/model_image.signed.{bin,hex} in the build directory.
#
# With MODEL_OTA_RELEASED_CONTEXT set (see model_ota_released_context()), the build is model-only:
# the model image links against that shipped firmware and the application build is blocked.
#
# Usage:
#   model_ota_axon_model(TARGET <id> HEADER <header> PARTITION_NODELABEL <label> VERSION <x.y.z>
#                        [NAME <name>] [PERSISTENT_VARS_CAP <n>] [ALLOCATE_PACKED_OUTPUT]
#                        [UUID_VID <vid>] [UUID_CID <cid>])
#
# TARGET <id>                  : Model slot ID, the loader is model_ota_load_axon_<id>()
# HEADER <header>              : Absolute path of the generated Axon model header
# PARTITION_NODELABEL <label>  : Devicetree node label of the model partition of the model slot
# VERSION <x.y.z>              : Model version. Written to the MCUboot header, and to the model
#                                image
# NAME <name>                  : Model name stored in the image (default: <id>)
# PERSISTENT_VARS_CAP <n>      : Firmware persistent-vars capacity in int32_t entries
#                                (default: what the model requires)
# ALLOCATE_PACKED_OUTPUT       : Firmware owns the model's packed-output buffer
# UUID_VID <vid>               : Vendor UUID of the signed image
# UUID_CID <cid>               : Image class UUID of the signed image
#
function(model_ota_axon_model)
  set(options ALLOCATE_PACKED_OUTPUT)
  set(oneValueArgs TARGET HEADER PARTITION_NODELABEL VERSION NAME PERSISTENT_VARS_CAP
                   UUID_VID UUID_CID)
  cmake_parse_arguments(AM "${options}" "${oneValueArgs}" "" ${ARGN})

  zephyr_check_no_arguments(model_ota_axon_model ${AM_UNPARSED_ARGUMENTS})
  zephyr_check_arguments_required_all(model_ota_axon_model AM
                                      TARGET HEADER PARTITION_NODELABEL VERSION)

  if(NOT CONFIG_BOOTLOADER_MCUBOOT)
    message(FATAL_ERROR "model_ota_axon_model(${AM_TARGET}): requires CONFIG_BOOTLOADER_MCUBOOT")
  endif()
  if(NOT EXISTS ${AM_HEADER})
    message(FATAL_ERROR "model_ota_axon_model(${AM_TARGET}): HEADER not found: ${AM_HEADER}")
  endif()
  if(NOT DEFINED AM_NAME)
    set(AM_NAME ${AM_TARGET})
  endif()

  model_ota_pack_version(${AM_VERSION} version_u32)

  get_filename_component(header_name ${AM_HEADER} NAME)
  set(work_dir ${CMAKE_BINARY_DIR}/model_ota/${AM_TARGET})
  file(MAKE_DIRECTORY ${work_dir})

  set(inspect_args)
  if(AM_PERSISTENT_VARS_CAP)
    list(APPEND inspect_args PERSISTENT_VARS_CAP ${AM_PERSISTENT_VARS_CAP})
  endif()
  if(AM_ALLOCATE_PACKED_OUTPUT)
    list(APPEND inspect_args ALLOCATE_PACKED_OUTPUT)
  endif()

  model_ota_axon_add_probe(OUT_OBJ probe_obj WORK_DIR ${work_dir} HEADER ${AM_HEADER})
  model_ota_axon_inspect(
    TARGET ${AM_TARGET}
    PROBE ${probe_obj}
    HEADER_NAME ${header_name}
    WORK_DIR ${work_dir}
    ${inspect_args}
  )

  # Firmware side. In a model-only build these are configured, but not built.
  model_ota_add_slot_library(
    TARGET ${AM_TARGET}
    SOURCE ${MODEL_OTA_AXON_SLOT_SRC}
    PARTITION_NODELABEL ${AM_PARTITION_NODELABEL}
    INCLUDES ${work_dir}
    DEPENDS model_ota_axon_metadata_${AM_TARGET}
  )
  model_ota_axon_add_app_stub(TARGET ${AM_TARGET} WORK_DIR ${work_dir})
  model_ota_context_add_slot(
    TARGET ${AM_TARGET}
    FLAVOR direct_axon
    PARTITION_NODELABEL ${AM_PARTITION_NODELABEL}
    WORK_DIR ${work_dir}
    MODEL_METADATA ${${AM_TARGET}_AXON_MODEL_METADATA}
  )

  zephyr_include_directories(${work_dir}/include)
  add_dependencies(zephyr_generated_headers model_ota_axon_metadata_${AM_TARGET})

  model_ota_axon_add_image_header(
    TARGET ${AM_TARGET}
    WORK_DIR ${work_dir}
    HEADER ${AM_HEADER}
    PARTITION_NODELABEL ${AM_PARTITION_NODELABEL}
    VERSION ${version_u32}
    NAME ${AM_NAME}
  )
  model_ota_add_image(
    TARGET ${AM_TARGET}
    OBJ_LIB model_ota_axon_image_header_${AM_TARGET}
    PARTITION_NODELABEL ${AM_PARTITION_NODELABEL}
    WORK_DIR ${work_dir}
    LINK_SCRIPTS ${MODEL_OTA_AXON_BINDINGS_LD}
    DEPENDS model_ota_axon_bindings
  )
  set(sign_args)
  if(AM_UUID_VID)
    list(APPEND sign_args UUID_VID ${AM_UUID_VID})
  endif()
  if(AM_UUID_CID)
    list(APPEND sign_args UUID_CID ${AM_UUID_CID})
  endif()
  model_ota_sign_image(
    TARGET ${AM_TARGET}
    PARTITION_NODELABEL ${AM_PARTITION_NODELABEL}
    WORK_DIR ${work_dir}
    VERSION ${AM_VERSION}
    ${sign_args}
  )
  get_property(slots GLOBAL PROPERTY model_ota_axon_model_slots)
  if(NOT slots)
    cmake_language(DEFER DIRECTORY ${CMAKE_SOURCE_DIR} CALL model_ota_axon_finalize)
  endif()
  set_property(GLOBAL APPEND PROPERTY model_ota_axon_model_slots ${AM_TARGET})
endfunction()

# Add the steps shared by all model_ota_axon_model() slots, after the last one: the binding table,
# model_ota_context.json and the firmware bindings. A model-only build adds only the bindings, from
# MODEL_OTA_RELEASED_CONTEXT.
function(model_ota_axon_finalize)
  zephyr_check_no_arguments(model_ota_axon_finalize ${ARGN})

  model_ota_released_context(released_context)
  if(released_context)
    model_ota_axon_add_bindings(CONTEXT ${released_context})
    model_ota_block_app_build()
  else()
    get_property(slots GLOBAL PROPERTY model_ota_axon_model_slots)

    set(model_metadata)
    set(metadata_targets)
    foreach(slot ${slots})
      list(APPEND model_metadata ${CMAKE_BINARY_DIR}/model_ota/${slot}/model_metadata.json)
      list(APPEND metadata_targets model_ota_axon_metadata_${slot})
    endforeach()

    model_ota_axon_add_binding_table(
      WORK_DIR ${CMAKE_BINARY_DIR}/model_ota
      MODEL_METADATA ${model_metadata}
      DEPENDS ${metadata_targets}
    )
    model_ota_export_context()
    model_ota_axon_add_bindings(CONTEXT ${MODEL_OTA_CONTEXT_OUTPUT})
    add_dependencies(model_ota_axon_bindings model_ota_context)
  endif()
endfunction()

#
# Compile the ELF probe for a generated Axon model header, with the application's C flags.
#
# Usage:
#   model_ota_axon_add_probe(OUT_OBJ <var> WORK_DIR <dir> HEADER <header>)
#
# OUT_OBJ <var>     : Return variable for the path of the probe object
# WORK_DIR <dir>    : Directory for the probe object and its dependency file
# HEADER <header>   : Absolute path of the generated Axon model header
#
function(model_ota_axon_add_probe)
  set(oneValueArgs OUT_OBJ WORK_DIR HEADER)
  cmake_parse_arguments(AP "" "${oneValueArgs}" "" ${ARGN})

  zephyr_check_no_arguments(model_ota_axon_add_probe ${AP_UNPARSED_ARGUMENTS})
  zephyr_check_arguments_required_all(model_ota_axon_add_probe AP OUT_OBJ WORK_DIR HEADER)

  get_filename_component(header_name ${AP_HEADER} NAME)
  model_ota_zephyr_c_compile_flags(zephyr_cflags)

  set(probe_o ${AP_WORK_DIR}/axon_probe.o)
  set(probe_d ${AP_WORK_DIR}/axon_probe.d)
  add_custom_command(
    OUTPUT ${probe_o}
    COMMAND ${CMAKE_C_COMPILER}
            -c ${MODEL_OTA_AXON_PROBE_SRC}
            -o ${probe_o}
            -MMD -MF ${probe_d}
            ${zephyr_cflags}
            -DMODEL_OTA_AXON_HEADER=\"${AP_HEADER}\"
    COMMAND_EXPAND_LISTS
    DEPENDS ${MODEL_OTA_AXON_PROBE_SRC} ${AP_HEADER}
    DEPFILE ${probe_d}
    COMMENT "Compiling Axon ELF probe (${header_name})"
    VERBATIM
  )
  set(${AP_OUT_OBJ} ${probe_o} PARENT_SCOPE)
endfunction()

#
# Run axon_elf.py inspect on a probe object and generate the model's metadata headers.
#
# Creates the custom target model_ota_axon_metadata_<id> and sets <id>_AXON_PRIVATE_HEADER,
# <id>_AXON_PUBLIC_HEADER and <id>_AXON_MODEL_METADATA in the caller's scope to the generated file
# paths.
#
# Usage:
#   model_ota_axon_inspect(TARGET <id> PROBE <obj> HEADER_NAME <name> WORK_DIR <dir>
#                          [PERSISTENT_VARS_CAP <n>] [ALLOCATE_PACKED_OUTPUT])
#
# TARGET <id>               : OTA slot ID
# PROBE <obj>               : Probe object from model_ota_axon_add_probe()
# HEADER_NAME <name>        : File name of the Axon model header the probe was compiled from
# WORK_DIR <dir>            : Output directory for the generated headers
# PERSISTENT_VARS_CAP <n>   : Firmware persistent-vars capacity in int32_t entries
#                             (default: what the model requires)
# ALLOCATE_PACKED_OUTPUT    : Firmware owns the model's packed-output buffer
#
function(model_ota_axon_inspect)
  set(options ALLOCATE_PACKED_OUTPUT)
  set(oneValueArgs TARGET PROBE HEADER_NAME WORK_DIR PERSISTENT_VARS_CAP)
  cmake_parse_arguments(AI "${options}" "${oneValueArgs}" "" ${ARGN})

  zephyr_check_arguments_required_all(model_ota_axon_inspect AI TARGET PROBE HEADER_NAME WORK_DIR)
  zephyr_check_no_arguments(model_ota_axon_inspect ${AI_UNPARSED_ARGUMENTS})

  set(private_h ${AI_WORK_DIR}/model_ota_axon_model_config.h)
  set(public_h ${AI_WORK_DIR}/include/model_ota/slots/${AI_TARGET}.h)
  set(model_metadata ${AI_WORK_DIR}/model_metadata.json)

  set(inspect_cmd
    ${PYTHON_EXECUTABLE} ${MODEL_OTA_AXON_ELF} inspect
    --probe ${AI_PROBE}
    --header-name ${AI_HEADER_NAME}
    --model-id ${AI_TARGET}
    --private-header ${private_h}
    --public-header ${public_h}
    --model-metadata ${model_metadata}
  )
  if(AI_PERSISTENT_VARS_CAP)
    list(APPEND inspect_cmd --persistent-vars-cap ${AI_PERSISTENT_VARS_CAP})
  endif()
  if(AI_ALLOCATE_PACKED_OUTPUT)
    list(APPEND inspect_cmd --allocate-packed-output)
  endif()

  add_custom_command(
    OUTPUT ${private_h} ${public_h} ${model_metadata}
    COMMAND ${inspect_cmd}
    DEPENDS ${AI_PROBE} ${MODEL_OTA_AXON_ELF}
            ${MODEL_OTA_TOOLS_DIR}/helpers.py ${MODEL_OTA_TOOLS_DIR}/elf_symbols.py
            ${MODEL_OTA_TOOLS_DIR}/model_contract.py
    COMMENT "Inspecting Axon model metadata (${AI_TARGET})"
    VERBATIM
  )
  add_custom_target(model_ota_axon_metadata_${AI_TARGET}
                    DEPENDS ${private_h} ${public_h} ${model_metadata})

  set(${AI_TARGET}_AXON_PRIVATE_HEADER ${private_h} PARENT_SCOPE)
  set(${AI_TARGET}_AXON_PUBLIC_HEADER ${public_h} PARENT_SCOPE)
  set(${AI_TARGET}_AXON_MODEL_METADATA ${model_metadata} PARENT_SCOPE)
endfunction()

#
# Add the firmware-owned storage of one Axon model slot as the object library
# model_ota_axon_storage_<id>, linked into the model_ota library. An object library, so the
# storage is in the link wherever the binding table that references it lands in the archive order.
#
# Usage:
#   model_ota_axon_add_app_stub(TARGET <id> WORK_DIR <dir>)
#
# TARGET <id>               : OTA slot ID, from model_ota_axon_inspect()
# WORK_DIR <dir>            : WORK_DIR passed to model_ota_axon_inspect()
#
function(model_ota_axon_add_app_stub)
  set(oneValueArgs TARGET WORK_DIR)
  cmake_parse_arguments(AS "" "${oneValueArgs}" "" ${ARGN})

  zephyr_check_no_arguments(model_ota_axon_add_app_stub ${AS_UNPARSED_ARGUMENTS})
  zephyr_check_arguments_required_all(model_ota_axon_add_app_stub AS TARGET WORK_DIR)

  set(lib model_ota_axon_storage_${AS_TARGET})

  add_library(${lib} OBJECT ${MODEL_OTA_AXON_APP_STUB_SRC})
  target_link_libraries(${lib} PRIVATE zephyr_interface)
  target_include_directories(${lib} PRIVATE ${AS_WORK_DIR})
  add_dependencies(${lib} zephyr_generated_headers model_ota_axon_metadata_${AS_TARGET})
  target_link_libraries(model_ota PRIVATE ${lib})
endfunction()

#
# Add the firmware binding table shared by all Axon model slots as the static library
# model_ota_axon_binding_table, linked into the model_ota library. Call once, after every slot.
#
# Usage:
#   model_ota_axon_add_binding_table(WORK_DIR <dir> MODEL_METADATA <file>... [DEPENDS <target>...])
#
# WORK_DIR <dir>            : Output directory for the generated binding table header
# MODEL_METADATA <file>...  : <id>_AXON_MODEL_METADATA of every slot, from
#                             model_ota_axon_inspect()
# DEPENDS <target>...       : Targets that generate the model metadata files
#
function(model_ota_axon_add_binding_table)
  set(oneValueArgs WORK_DIR)
  set(multiValueArgs MODEL_METADATA DEPENDS)
  cmake_parse_arguments(BT "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  zephyr_check_no_arguments(model_ota_axon_add_binding_table ${BT_UNPARSED_ARGUMENTS})
  zephyr_check_arguments_required_all(model_ota_axon_add_binding_table BT WORK_DIR MODEL_METADATA)

  set(binding_h ${BT_WORK_DIR}/model_ota_axon_binding_table.h)
  set(binding_cmd
    ${PYTHON_EXECUTABLE} ${MODEL_OTA_AXON_ELF} binding-table
    --output ${binding_h}
  )
  foreach(model_metadata ${BT_MODEL_METADATA})
    list(APPEND binding_cmd --model-metadata ${model_metadata})
  endforeach()

  add_custom_command(
    OUTPUT ${binding_h}
    COMMAND ${binding_cmd}
    DEPENDS ${BT_MODEL_METADATA} ${MODEL_OTA_AXON_ELF} ${MODEL_OTA_TOOLS_DIR}/model_contract.py
    COMMENT "Generating Axon binding table"
    VERBATIM
  )
  add_custom_target(model_ota_axon_binding_table_header DEPENDS ${binding_h})
  if(BT_DEPENDS)
    add_dependencies(model_ota_axon_binding_table_header ${BT_DEPENDS})
  endif()

  set(lib model_ota_axon_binding_table)

  add_library(${lib} STATIC ${MODEL_OTA_AXON_BINDING_TABLE_SRC})
  target_link_libraries(${lib} PRIVATE zephyr_interface)
  target_include_directories(${lib} PRIVATE ${BT_WORK_DIR})
  add_dependencies(${lib} zephyr_generated_headers model_ota_axon_binding_table_header)
  target_link_libraries(model_ota PRIVATE ${lib})
endfunction()

# Add the header of the Axon model image of one model slot as the object library
# model_ota_axon_image_header_<id>, for model_ota_add_image(). Not linked into the firmware.
#
# Usage:
#   model_ota_axon_add_image_header(TARGET <id> WORK_DIR <dir> HEADER <header>
#                                   PARTITION_NODELABEL <label> VERSION <n> [NAME <name>])
#
# TARGET <id>                  : OTA slot ID, from model_ota_axon_inspect()
# WORK_DIR <dir>               : WORK_DIR passed to model_ota_axon_inspect()
# HEADER <header>              : Absolute path of the generated Axon model header
# PARTITION_NODELABEL <label>  : Devicetree node label of the model partition of the model slot
# VERSION <n>                  : Model version stored in the image, a 32-bit number
# NAME <name>                  : Model name stored in the image (default: <id>)
#
function(model_ota_axon_add_image_header)
  set(oneValueArgs TARGET WORK_DIR HEADER PARTITION_NODELABEL VERSION NAME)
  cmake_parse_arguments(IH "" "${oneValueArgs}" "" ${ARGN})

  zephyr_check_no_arguments(model_ota_axon_add_image_header ${IH_UNPARSED_ARGUMENTS})
  zephyr_check_arguments_required_all(model_ota_axon_add_image_header IH
                                      TARGET WORK_DIR HEADER PARTITION_NODELABEL VERSION)

  if(NOT DEFINED IH_NAME)
    set(IH_NAME ${IH_TARGET})
  endif()

  dt_nodelabel(node NODELABEL ${IH_PARTITION_NODELABEL} REQUIRED)
  dt_reg_addr(addr PATH ${node})
  get_filename_component(header_dir ${IH_HEADER} DIRECTORY)

  set(lib model_ota_axon_image_header_${IH_TARGET})

  add_library(${lib} OBJECT ${MODEL_OTA_AXON_IMAGE_HEADER_SRC})
  target_link_libraries(${lib} PRIVATE zephyr_interface)
  target_include_directories(${lib} PRIVATE
    ${MODEL_OTA_LIB_DIR}/include
    ${IH_WORK_DIR}
    ${header_dir}
  )
  target_compile_definitions(${lib} PRIVATE
    MODEL_OTA_PARTITION_BASE=${addr}u
    MODEL_OTA_IMAGE_OFFSET=${MODEL_OTA_IMAGE_OFFSET}
    MODEL_IMAGE_NAME=\"${IH_NAME}\"
    MODEL_IMAGE_VERSION=${IH_VERSION}u
  )
  add_dependencies(${lib} zephyr_generated_headers model_ota_axon_metadata_${IH_TARGET})
endfunction()

#
# Resolve the firmware bindings every model image links against as the linker script
# MODEL_OTA_AXON_BINDINGS_LD, in the custom target model_ota_axon_bindings.
#
# Usage:
#   model_ota_axon_add_bindings(CONTEXT <file>)
#
# CONTEXT <file>  : model_ota_context.json of the firmware the model images are built for
#
function(model_ota_axon_add_bindings)
  set(oneValueArgs CONTEXT)
  cmake_parse_arguments(FB "" "${oneValueArgs}" "" ${ARGN})

  zephyr_check_no_arguments(model_ota_axon_add_bindings ${FB_UNPARSED_ARGUMENTS})
  zephyr_check_arguments_required_all(model_ota_axon_add_bindings FB CONTEXT)

  add_custom_command(
    OUTPUT ${MODEL_OTA_AXON_BINDINGS_LD}
    COMMAND ${PYTHON_EXECUTABLE} ${MODEL_OTA_AXON_ELF} provide
            --context ${FB_CONTEXT}
            --output ${MODEL_OTA_AXON_BINDINGS_LD}
    DEPENDS ${FB_CONTEXT} ${MODEL_OTA_AXON_ELF}
    COMMENT "Resolving Axon firmware bindings (${FB_CONTEXT})"
    VERBATIM
  )
  add_custom_target(model_ota_axon_bindings DEPENDS ${MODEL_OTA_AXON_BINDINGS_LD})
endfunction()
