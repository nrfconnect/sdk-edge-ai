/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#include <stdbool.h>
#include <stdint.h>

#include <zephyr/kernel.h>
#include <zcbor_encode.h>

#include "nrf_edgeai_obsv_encode.h"
#include <nrf_edgeai_obsv/nrf_edgeai_obsv.h>
#include <nrf_edgeai_obsv/nrf_edgeai_obsv_core.h>

/* CBOR schema is defined authoritatively in lib/nrf_edgeai_obsv/obsv.cddl. */

/* CBOR major type 4 (array), bits [7:5] = 0b100. */
#define CBOR_MAJOR_TYPE_ARRAY 0x80U

#define OBSV_FORMAT_VERSION      3
#define OBSV_TOP_MAP_ELEMENTS    5
#define OBSV_MODEL_MAP_ELEMENTS  4
#define OBSV_METRIC_MAP_ELEMENTS 3 /* id, v, d; "c" adds one when the metric has config */

/* Five nesting levels: top map → metrics list → metric map → data list → row list. */
#define OBSV_ENCODE_BACKUPS 5

struct encode_ctx {
	zcbor_state_t *zs;
	bool ok;
};

static bool encode_counts(zcbor_state_t *zs, const nrf_edgeai_obsv_metric_snapshot_t *snap)
{
	const uint16_t rows = snap->num_rows;
	const uint16_t cols = snap->num_cols;
	bool ok;

	switch (snap->counts_type) {
	case NRF_EDGEAI_OBSV_COUNTS_U32:
		ok = (snap->counts != NULL);
		break;
	case NRF_EDGEAI_OBSV_COUNTS_U16:
		ok = (snap->counts16 != NULL);
		break;
	default:
		ok = false;
		break;
	}

	bool is_counts16 = (snap->counts_type == NRF_EDGEAI_OBSV_COUNTS_U16);

	ok = ok && zcbor_list_start_encode(zs, rows);

	for (uint16_t r = 0; ok && r < rows; r++) {
		ok = zcbor_list_start_encode(zs, cols);
		for (uint16_t c = 0; ok && c < cols; c++) {
			const size_t i = (size_t)r * cols + c;
			const uint32_t v = is_counts16 ? snap->counts16[i] : snap->counts[i];

			ok = zcbor_uint32_put(zs, v);
		}
		ok = ok && zcbor_list_end_encode(zs, cols);
	}

	return ok && zcbor_list_end_encode(zs, rows);
}

/* Encode a row-major signed matrix as a CBOR list of row lists */
static bool encode_matrix_int(zcbor_state_t *zs, const int32_t *p, uint16_t rows, uint16_t cols)
{
	bool ok = zcbor_list_start_encode(zs, rows);

	for (uint16_t r = 0; ok && r < rows; r++) {
		ok = zcbor_list_start_encode(zs, cols);
		for (uint16_t c = 0; ok && c < cols; c++) {
			ok = zcbor_int32_put(zs, p[(size_t)r * cols + c]);
		}
		ok = ok && zcbor_list_end_encode(zs, cols);
	}

	return ok && zcbor_list_end_encode(zs, rows);
}

static bool encode_metric(const nrf_edgeai_obsv_metric_snapshot_t *snap, void *user)
{
	struct encode_ctx *ec = user;
	zcbor_state_t *zs = ec->zs;
	bool ok = ec->ok;

	const bool has_cfg =
		(snap->config != NULL) && (snap->config_rows > 0U) && (snap->config_cols > 0U);
	const size_t map_len = OBSV_METRIC_MAP_ELEMENTS + (has_cfg ? 1U : 0U);

	ok = ok && zcbor_map_start_encode(zs, map_len);
	ok = ok && zcbor_tstr_put_lit(zs, "id");
	ok = ok && zcbor_uint32_put(zs, snap->metric_id);
	ok = ok && zcbor_tstr_put_lit(zs, "v");
	ok = ok && zcbor_uint32_put(zs, snap->version);
	ok = ok && zcbor_tstr_put_lit(zs, "d");

	ok = ok && encode_counts(zs, snap);

	if (has_cfg) {
		ok = ok && zcbor_tstr_put_lit(zs, "c");
		ok = ok &&
		     encode_matrix_int(zs, snap->config, snap->config_rows, snap->config_cols);
	}

	ok = ok && zcbor_map_end_encode(zs, map_len);

	ec->ok = ok;
	return ok;
}

size_t nrf_edgeai_obsv_encode_cbor(nrf_edgeai_obsv_core_t *state, uint8_t *buf, size_t max_len)
{
	if ((state == NULL) || (buf == NULL) || (max_len == 0U)) {
		return 0;
	}

	ZCBOR_STATE_E(zs, OBSV_ENCODE_BACKUPS, buf, max_len, 0);

	bool ok = zcbor_map_start_encode(zs, OBSV_TOP_MAP_ELEMENTS);

	ok = ok && zcbor_tstr_put_lit(zs, "format_version");
	ok = ok && zcbor_uint32_put(zs, OBSV_FORMAT_VERSION);

	ok = ok && zcbor_tstr_put_lit(zs, "num_inferences");
	ok = ok && zcbor_uint32_put(zs, state->num_inferences);

	ok = ok && zcbor_tstr_put_lit(zs, "num_features");
	ok = ok && zcbor_uint32_put(zs, state->num_features);

	ok = ok && zcbor_tstr_put_lit(zs, "model");
	ok = ok && zcbor_map_start_encode(zs, OBSV_MODEL_MAP_ELEMENTS);
	ok = ok && zcbor_tstr_put_lit(zs, "id");
	ok = ok && zcbor_uint32_put(zs, state->model.model_id);
	ok = ok && zcbor_tstr_put_lit(zs, "num_classes");
	ok = ok && zcbor_uint32_put(zs, state->model.num_classes);
	ok = ok && zcbor_tstr_put_lit(zs, "num_features");
	ok = ok && zcbor_uint32_put(zs, state->model.num_features);
	ok = ok && zcbor_tstr_put_lit(zs, "version");
	ok = ok && zcbor_uint32_put(zs, state->model.version);
	ok = ok && zcbor_map_end_encode(zs, OBSV_MODEL_MAP_ELEMENTS);

	ok = ok && zcbor_tstr_put_lit(zs, "metrics");
	ok = ok && zcbor_list_start_encode(zs, state->num_metrics);

	if (ok) {
		struct encode_ctx ec = {.zs = zs, .ok = true};

		(void)nrf_edgeai_obsv_core_for_each_metric(state, encode_metric, &ec);
		ok = ec.ok;
	}

	ok = ok && zcbor_list_end_encode(zs, state->num_metrics);
	ok = ok && zcbor_map_end_encode(zs, OBSV_TOP_MAP_ELEMENTS);

	if (!ok) {
		return 0;
	}

	return (size_t)(zs->payload - buf);
}

size_t nrf_edgeai_obsv_encode(nrf_edgeai_obsv_ctx_t *ctx, uint8_t *buf, size_t max_len)
{
	if ((ctx == NULL) || (buf == NULL) || (max_len == 0U)) {
		return 0U;
	}

	k_mutex_lock(&ctx->lock, K_FOREVER);

	size_t len = nrf_edgeai_obsv_encode_cbor(&ctx->state, buf, max_len);

	k_mutex_unlock(&ctx->lock);

	return len;
}

size_t nrf_edgeai_obsv_encode_list(nrf_edgeai_obsv_ctx_t *const *ctxs, uint8_t n, uint8_t *buf,
				   size_t max_len)
{
	if ((ctxs == NULL) || (buf == NULL) || (max_len == 0U) || (n == 0U)) {
		return 0U;
	}

	/* One-byte CBOR array header is only valid for n <= 23 (CBOR tiny integer). */
	if ((n > 23U) || (max_len < 1U)) {
		return 0U;
	}

	uint8_t *p = buf;
	size_t remaining = max_len;

	*p++ = (uint8_t)(CBOR_MAJOR_TYPE_ARRAY | n);
	remaining--;

	for (uint8_t i = 0; i < n; i++) {
		size_t len = nrf_edgeai_obsv_encode(ctxs[i], p, remaining);

		if ((len == 0U) || (len > remaining)) {
			return 0U;
		}

		p += len;
		remaining -= len;
	}

	return (size_t)(p - buf);
}

size_t nrf_edgeai_obsv_encode_list_and_reset(nrf_edgeai_obsv_ctx_t *const *ctxs, uint8_t n,
					     uint8_t *buf, size_t max_len)
{
	if ((ctxs == NULL) || (buf == NULL) || (max_len == 0U) || (n == 0U) || (n > 23U)) {
		return 0U;
	}

	for (uint8_t i = 0; i < n; i++) {
		k_mutex_lock(&ctxs[i]->lock, K_FOREVER);
	}

	uint8_t *p = buf;
	size_t remaining = max_len - 1U;
	bool ok = true;

	*p++ = (uint8_t)(CBOR_MAJOR_TYPE_ARRAY | n);

	for (uint8_t i = 0; ok && (i < n); i++) {
		size_t len = nrf_edgeai_obsv_encode_cbor(&ctxs[i]->state, p, remaining);

		if ((len == 0U) || (len > remaining)) {
			ok = false;
		} else {
			p += len;
			remaining -= len;
		}
	}

	/* Reset only after the whole list encoded: a failed encode keeps the data. */
	if (ok) {
		for (uint8_t i = 0; i < n; i++) {
			(void)nrf_edgeai_obsv_core_reset(&ctxs[i]->state);
		}
	}

	for (uint8_t i = n; i > 0U; i--) {
		k_mutex_unlock(&ctxs[i - 1U]->lock);
	}

	return ok ? (size_t)(p - buf) : 0U;
}
