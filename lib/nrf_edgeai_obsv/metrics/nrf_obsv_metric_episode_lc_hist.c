/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <nrf_edgeai_obsv/nrf_edgeai_obsv_metrics.h>

#define METRIC_EPISODE_LC_HIST_VERSION 1

#define LEN_BINS    NRF_EDGEAI_OBSV_ELCH_LEN_BINS
#define CONF_BINS   NRF_EDGEAI_OBSV_ELCH_CONF_BINS
#define LEN_PROFILE CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_LEN_PROFILE
#define TOL         CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_TOL

#define NO_CUR_CLASS 0xFFFFU

#if LEN_PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_LINEAR
/* Width, in inferences, of a linear bin: LINEAR_TOP_BIN inferences spread over LEN_BINS
 * bins, rounded up; 1 when LINEAR_TOP_BIN is 0 or not above LEN_BINS.
 */
#define LINEAR_TOP_BIN CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_LINEAR_TOP_BIN
#if LINEAR_TOP_BIN > LEN_BINS
#define LINEAR_WIDTH ((LINEAR_TOP_BIN + LEN_BINS - 1U) / LEN_BINS)
#else
#define LINEAR_WIDTH 1U
#endif
#endif

/*
 * Episode Length-Confidence Histogram: per class, a 2-D histogram of completed
 * episodes of the dominant class, by mean top-1 probability (rows) and length in
 * inferences (columns). Episodes follow the streak rule of the class predictions
 * distribution: up to TOL consecutive mismatching frames are bridged and not counted;
 * when the tolerance runs out, the trailing bridged run of the breaking class plus the
 * breaking frame start the next episode, so a real class change loses no frames.
 *
 * The episode's mean top-1 probability is a running mean, mean += (p - mean) / n, updated
 * on every inference of the episode. Unlike a float sum it stays in [0, 1], so its rounding
 * error does not grow with the episode length (a float sum stalls once it reaches 2^24).
 * That costs one float division per inference; the mean is binned when the episode ends.
 *
 * Storage layout:
 *
 *   offset 0             : _nrf_obsv_elch_hdr_t
 *   offset sizeof(hdr)   : uint16_t counts[num_classes * CONF_BINS][LEN_BINS]
 *                          (row = class * CONF_BINS + conf_bin), saturating at
 *                          UINT16_MAX
 *
 * (hdr + 1) steps past the header to the first counter.
 */

static inline uint16_t *elch_counts(const _nrf_obsv_elch_hdr_t *hdr)
{
	return (uint16_t *)(hdr + 1);
}

#if (LEN_PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_UNIVERSAL) ||                                 \
	(LEN_PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_OCTAVE)

static inline uint32_t floor_log2(uint32_t x)
{
	return 31U - (uint32_t)__builtin_clz(x);
}
#endif

static uint32_t elch_len_bin(const _nrf_obsv_elch_hdr_t *hdr, uint32_t len)
{
	uint32_t bin;

#if LEN_PROFILE != NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_CUSTOM
	(void)hdr;
#endif

#if LEN_PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_LINEAR
	bin = (len - 1U) / LINEAR_WIDTH;
#elif LEN_PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_OCTAVE
	bin = floor_log2(len);
#elif LEN_PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_UNIVERSAL
	if (len < 4U) {
		/* 1, 2, 3: one bin each. */
		bin = len - 1U;
	} else {
		const uint32_t msb = floor_log2(len);

		if (msb < 4U) {
			/* 4-15: two bins per octave, split by the bit below the MSB. */
			bin = 3U + ((msb - 2U) << 1) + ((len >> (msb - 1U)) & 1U);
		} else {
			/* 16 and longer: one bin per two octaves. */
			bin = 7U + ((msb - 4U) >> 1);
		}
	}
#elif LEN_PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_CUSTOM
	/* Largest i with bounds[i] <= len; bounds[0] == 1 <= len. The bounds are
	 * positive int32 values (checked by create()).
	 */
	const int32_t *bounds = &hdr->cfg[NRF_EDGEAI_OBSV_ELCH_CFG_LEN_BOUNDS];
	uint32_t lo = 0U;
	uint32_t hi = LEN_BINS - 1U;

	while (lo < hi) {
		const uint32_t mid = (lo + hi + 1U) >> 1;

		if ((uint32_t)bounds[mid] <= len) {
			lo = mid;
		} else {
			hi = mid - 1U;
		}
	}
	bin = lo;
#else
#error "CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_LEN_PROFILE must be 0, 1, 2 or 3"
#endif

	return (bin < LEN_BINS) ? bin : (LEN_BINS - 1U);
}

/* Lower bound, in inferences, of length bin @i, as reported in the config row. Only
 * used at creation. The standard profiles compute it (elch_len_bin() does not read it);
 * the custom profile takes it from the caller's table.
 */
static uint32_t elch_len_lower_bound(const uint32_t *p_len_bounds, uint32_t i)
{
#if LEN_PROFILE != NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_CUSTOM
	(void)p_len_bounds;
#endif

#if LEN_PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_LINEAR
	return i * LINEAR_WIDTH + 1U;
#elif LEN_PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_OCTAVE
	return 1UL << i;
#elif LEN_PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_UNIVERSAL
	if (i < 3U) {
		return i + 1U; /* 1, 2, 3 */
	}
	if (i < 7U) {
		return (2U + ((i - 3U) & 1U)) << (((i - 3U) >> 1) + 1U); /* 4, 6, 8, 12 */
	}
	return 16UL << (2U * (i - 7U)); /* 16, 64, 256, ... */
#else
	return p_len_bounds[i];
#endif
}

/* Top-1 probability clamped to [0, 1]; NaN counts as 0. */
static inline float elch_clamp01(float p)
{
	if (!(p > 0.0f)) {
		return 0.0f;
	}
	return (p < 1.0f) ? p : 1.0f;
}

/* Fold @p q into @p mean, the mean of @p n - 1 values, giving the mean of @p n. */
static inline float elch_mean_add(float mean, float q, uint32_t n)
{
	return mean + (q - mean) / (float)n;
}

/* Mean confidence bin floor(mean * CONF_BINS), mean == 1 in the last bin. */
static inline uint32_t elch_conf_bin(float mean)
{
	const uint32_t bin = (uint32_t)(mean * (float)CONF_BINS);

	return (bin < CONF_BINS) ? bin : (CONF_BINS - 1U);
}

/* Count the running episode, which has just ended, into its cell; a full cell stays full. */
static void elch_record(const _nrf_obsv_elch_hdr_t *hdr)
{
	const size_t row = (size_t)hdr->cur_class * CONF_BINS + elch_conf_bin(hdr->cur_mean);
	uint16_t *cell = &elch_counts(hdr)[row * LEN_BINS + elch_len_bin(hdr, hdr->cur_len)];

	if (*cell < UINT16_MAX) {
		(*cell)++;
	}
}

static void elch_clear(void *priv)
{
	_nrf_obsv_elch_hdr_t *hdr = priv;

	memset(elch_counts(hdr), 0,
	       sizeof(uint16_t) * (size_t)hdr->num_classes * CONF_BINS * LEN_BINS);
	hdr->cur_class = NO_CUR_CLASS;
	hdr->cur_len = 0U;
	hdr->cur_mean = 0.0f;
	hdr->cur_miss = 0U;
	hdr->alt_class = NO_CUR_CLASS;
	hdr->alt_len = 0U;
	hdr->alt_mean = 0.0f;
}

static void elch_init(const void *p_cfg, void *priv)
{
	(void)p_cfg;

	elch_clear(priv);
}

static void elch_update(const float *p_probs, uint16_t n,
			const nrf_edgeai_obsv_probs_info_t *p_info, void *priv)
{
	_nrf_obsv_elch_hdr_t *hdr = priv;
	const uint16_t cls = p_info->cls;
	const float q = elch_clamp01(p_info->top1);

	(void)p_probs;
	assert(n <= hdr->num_classes);

	if (hdr->cur_class == NO_CUR_CLASS) {
		/* Start the first episode. */
		hdr->cur_class = cls;
		hdr->cur_len = 1U;
		hdr->cur_mean = q;
		return;
	}

	if (cls == hdr->cur_class) {
		/* Extend, and refill the tolerance. A length at UINT32_MAX stops growing, and
		 * so does the mean, so it stays the mean of the frames counted.
		 */
		if (hdr->cur_len < UINT32_MAX) {
			hdr->cur_len++;
			hdr->cur_mean = elch_mean_add(hdr->cur_mean, q, hdr->cur_len);
		}
		hdr->cur_miss = 0U;
		hdr->alt_len = 0U;
		return;
	}

#if TOL == 0
	const bool tol_exhausted = true; /* No tolerance: every mismatch ends the episode. */
#else
	const bool tol_exhausted = (hdr->cur_miss >= TOL);
#endif

	if (tol_exhausted) {
		/* Tolerance exhausted: the episode ends here. The trailing bridged run of this
		 * class, if any, and this frame start the next one.
		 */
		uint32_t len = 1U;
		float mean = q;

		if ((hdr->alt_len > 0U) && (hdr->alt_class == cls)) {
			len += hdr->alt_len;
			mean = elch_mean_add(hdr->alt_mean, q, len);
		}
		elch_record(hdr);
		hdr->cur_class = cls;
		hdr->cur_len = len;
		hdr->cur_mean = mean;
		hdr->cur_miss = 0U;
		hdr->alt_len = 0U;
		return;
	}

	/* Bridge a tolerated mismatch: not counted into the episode. Keep it as a possible
	 * start of the next episode (only the trailing run of a single class).
	 */
	if ((hdr->alt_len > 0U) && (hdr->alt_class == cls)) {
		hdr->alt_len++;
		hdr->alt_mean = elch_mean_add(hdr->alt_mean, q, hdr->alt_len);
	} else {
		hdr->alt_class = cls;
		hdr->alt_len = 1U;
		hdr->alt_mean = q;
	}
	hdr->cur_miss++;
}

static void elch_snapshot(nrf_edgeai_obsv_metric_snapshot_t *out, void *priv)
{
	const _nrf_obsv_elch_hdr_t *hdr = priv;

	out->metric_id = NRF_EDGEAI_OBSV_METRIC_ID_EPISODE_LC_HIST;
	out->version = METRIC_EPISODE_LC_HIST_VERSION;
	out->num_rows = (uint16_t)(hdr->num_classes * CONF_BINS);
	out->num_cols = LEN_BINS;
	out->counts_type = NRF_EDGEAI_OBSV_COUNTS_U16;
	out->counts16 = elch_counts(hdr);
	out->config_rows = 1;
	out->config_cols = NRF_EDGEAI_OBSV_ELCH_CFG_COUNT;
	out->config = hdr->cfg;
}

void nrf_edgeai_obsv_metric_elch_create(nrf_edgeai_obsv_metric_t *metric, void *buf,
					uint16_t n_classes, const uint32_t *p_custom_len_bounds)
{
	assert((uintptr_t)buf % sizeof(uint32_t) == 0);
	assert(n_classes > 0U);
	/* The custom profile needs the table; the others compute their bounds and take none,
	 * so a table passed with them is a configuration mistake, not something to ignore.
	 */
#if LEN_PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_CUSTOM
	assert(p_custom_len_bounds != NULL);
#else
	assert(p_custom_len_bounds == NULL);
#endif
	/* The snapshot row count is a uint16_t. */
	assert((uint32_t)n_classes * CONF_BINS <= UINT16_MAX);

	_nrf_obsv_elch_hdr_t *hdr = buf;

	hdr->num_classes = n_classes;
	hdr->cfg[NRF_EDGEAI_OBSV_ELCH_CFG_LEN_PROFILE] = LEN_PROFILE;
	hdr->cfg[NRF_EDGEAI_OBSV_ELCH_CFG_TOL] = TOL;

	for (uint32_t i = 0; i < LEN_BINS; i++) {
		const uint32_t bound = elch_len_lower_bound(p_custom_len_bounds, i);

		/* Holds by construction for the standard profiles; checks the custom table. */
		assert((i == 0U) ? (bound == 1U)
				 : (bound > (uint32_t)hdr->cfg[NRF_EDGEAI_OBSV_ELCH_CFG_LEN_BOUNDS +
							       i - 1U]));
		assert(bound <= (uint32_t)INT32_MAX);
		hdr->cfg[NRF_EDGEAI_OBSV_ELCH_CFG_LEN_BOUNDS + i] = (int32_t)bound;
	}

	hdr->cur_class = NO_CUR_CLASS;
	hdr->cur_len = 0U;
	hdr->cur_mean = 0.0f;
	hdr->cur_miss = 0U;
	hdr->alt_class = NO_CUR_CLASS;
	hdr->alt_len = 0U;
	hdr->alt_mean = 0.0f;

	*metric = (nrf_edgeai_obsv_metric_t){
		.init = elch_init,
		.update_probs = elch_update,
		.update_features = NULL,
		.clear = elch_clear,
		.finalize = NULL,
		.snapshot = elch_snapshot,
		.priv = buf,
	};
}
