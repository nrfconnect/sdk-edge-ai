/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#include <assert.h>
#include <stdint.h>
#include <string.h>

#include <nrf_edgeai_obsv/nrf_edgeai_obsv_metrics.h>

#define METRIC_FEATURES_RANGE_HEALTH_VERSION 1

/* Row indices in the snapshot (num_rows == NRF_EDGEAI_OBSV_FRH_NUM_ROWS). */
#define FRH_ROW_POSITION  0U
#define FRH_ROW_OOR_COUNT 1U

/*
 * Features range health compares every feature value with the range the model was
 * trained on, [min, max] from the model's feature scaling tables, and folds the
 * result into two histograms of bin_num bins. With
 *
 *   pos[i] = (f[i] - min[i]) / (max[i] - min[i])        (0 = min, 1 = max)
 *
 *   row 0 position      one count per monitored feature value: bin
 *                       min(floor(clip(pos, 0, 1) * bin_num), bin_num - 1). A value
 *                       below the range counts in bin 0, above it in the top bin;
 *                       NaN is not counted. Where the inputs sit inside the range.
 *   row 1 oor_count     one count per frame, where K is the number of features outside
 *                       [min, max] (NaN included) and n the number of features. Bin 0
 *                       is exactly K == 0. Bins 1..bin_num - 1 spread K = 1..n evenly:
 *                       bin ceil(K * (bin_num - 1) / n), so the top bin is K == n.
 *
 * A feature whose scale has max <= min (or NaN) carries no range and is not
 * monitored. Row 1 sums to the number of frames; row 0 to the frames times the
 * monitored features, minus NaNs.
 *
 * The minimum table is used by reference: the header holds a pointer to the caller's
 * p_scale_min, which must outlive the metric. Only the range max - min is stored,
 * computed once at create time in float32 (the maximum table is not kept), so the
 * per-frame test is (f - min) / range.
 *
 * Storage layout:
 *
 *   offset 0                    : _nrf_obsv_frh_hdr_t   (2 * sizeof(void *) bytes)
 *   after the header            : float    range[num_features]
 *   after the range             : uint32_t counts[NUM_ROWS * bin_num]    (row-major)
 */

static inline float *frh_range(const _nrf_obsv_frh_hdr_t *hdr)
{
	return (float *)(hdr + 1);
}

static inline uint32_t *frh_counts(const _nrf_obsv_frh_hdr_t *hdr)
{
	return (uint32_t *)(frh_range(hdr) + hdr->num_features);
}

static void frh_clear(void *priv)
{
	const _nrf_obsv_frh_hdr_t *hdr = priv;

	memset(frh_counts(hdr), 0, sizeof(uint32_t) * NRF_EDGEAI_OBSV_FRH_NUM_ROWS * hdr->bin_num);
}

static void frh_init(const void *p_cfg, void *priv)
{
	(void)p_cfg;

	frh_clear(priv);
}

static void frh_update(const float *p_feats, uint16_t n, void *priv)
{
	const _nrf_obsv_frh_hdr_t *hdr = priv;
	const uint8_t bins = hdr->bin_num;

	assert(n == hdr->num_features);

	/* A vector of the wrong length cannot be matched with the scales; ignore it
	 * rather than count it against the wrong features.
	 */
	if (n != hdr->num_features) {
		return;
	}

	const float *p_min = hdr->p_min;
	const float *p_range = frh_range(hdr);
	uint32_t *pos_row = frh_counts(hdr) + FRH_ROW_POSITION * bins;
	uint32_t *oor_row = frh_counts(hdr) + FRH_ROW_OOR_COUNT * bins;

	uint16_t oor = 0;

	for (uint16_t i = 0; i < n; i++) {
		const float range = p_range[i];

		/* Also rejects a NaN range. */
		if (!(range > 0.0f)) {
			continue;
		}

		const float pos = (p_feats[i] - p_min[i]) / range;

		if ((pos >= 0.0f) && (pos <= 1.0f)) {
			uint32_t b = (uint32_t)(pos * (float)bins);

			pos_row[(b < bins) ? b : (uint32_t)(bins - 1U)]++;
			continue;
		}

		oor++;
		if (pos < 0.0f) {
			pos_row[0]++;
		} else if (pos > 1.0f) {
			pos_row[bins - 1U]++;
		}
		/* else NaN: out of range, but on neither side of it. */
	}

	/* Bin 0 is exactly K == 0; bins 1..bins-1 spread K = 1..n evenly (ceil), so the
	 * top bin takes K == n.
	 */
	const uint32_t ob = ((uint32_t)oor * (bins - 1U) + n - 1U) / n;

	oor_row[(ob < bins) ? ob : (uint32_t)(bins - 1U)]++;
}

static void frh_snapshot(nrf_edgeai_obsv_metric_snapshot_t *out, void *priv)
{
	const _nrf_obsv_frh_hdr_t *hdr = priv;

	out->metric_id = NRF_EDGEAI_OBSV_METRIC_ID_FEATURES_RANGE_HEALTH;
	out->version = METRIC_FEATURES_RANGE_HEALTH_VERSION;
	out->num_rows = NRF_EDGEAI_OBSV_FRH_NUM_ROWS;
	out->num_cols = hdr->bin_num;
	out->counts_type = NRF_EDGEAI_OBSV_COUNTS_U32;
	out->counts = frh_counts(hdr);
}

void nrf_edgeai_obsv_metric_frh_create(nrf_edgeai_obsv_metric_t *metric, void *buf,
				       uint16_t n_features, const float *p_scale_min,
				       const float *p_scale_max)
{
	assert((uintptr_t)buf % _Alignof(_nrf_obsv_frh_hdr_t) == 0);
	assert(n_features > 0);
	assert(p_scale_min != NULL);
	assert(p_scale_max != NULL);

	_nrf_obsv_frh_hdr_t *hdr = buf;

	hdr->p_min = p_scale_min;
	hdr->num_features = n_features;
	hdr->bin_num = (uint8_t)CONFIG_NRF_EDGEAI_OBSV_FEATURES_RANGE_HEALTH_BIN_NUM;

	float *p_range = frh_range(hdr);

	for (uint16_t i = 0; i < n_features; i++) {
		p_range[i] = p_scale_max[i] - p_scale_min[i];
	}

	*metric = (nrf_edgeai_obsv_metric_t){
		.init = frh_init,
		.update_probs = NULL,
		.update_features = frh_update,
		.clear = frh_clear,
		.finalize = NULL,
		.snapshot = frh_snapshot,
		.priv = buf,
	};
}
