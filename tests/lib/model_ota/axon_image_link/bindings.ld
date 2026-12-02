/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

/*
 * Placeholder addresses of the firmware symbols the model image binds to, only to resolve the
 * image link. They are in the Cortex-M vendor-specific system region, which is not mapped on the
 * nRF54L, so the image must never be loaded against them.
 */

PROVIDE(axon_model_okay_nordic_persistent_vars = 0xFFFFF000);
PROVIDE(axonpro_int8_packing_filter = 0xFFFFF100);
PROVIDE(nrf_axon_interlayer_buffer = 0xFFFFF200);
PROVIDE(nrf_axon_nn_op_extension_sigmoid_v2 = 0xFFFFF300);
PROVIDE(okay_nordic_input_vector_list = 0xFFFFF400);
