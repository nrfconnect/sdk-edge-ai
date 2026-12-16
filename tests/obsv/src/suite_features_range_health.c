/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#include "common.h"

#include <math.h>

#include <nrf_edgeai_obsv/nrf_edgeai_obsv_metrics.h>

#define FRH_BINS     CONFIG_NRF_EDGEAI_OBSV_FEATURES_RANGE_HEALTH_BIN_NUM
#define FRH_ROWS     NRF_EDGEAI_OBSV_FRH_NUM_ROWS
#define FRH_FEATURES 5

/* Row layout, mirrors the metric implementation. */
#define ROW_POSITION  0
#define ROW_OOR_COUNT 1

/*
 * Feature scales used by every test (reset in frh_setup):
 *
 *   feature   min    max    range
 *   0          0      1       1
 *   1         -1      1       2
 *   2         10     20      10
 *   3          0      4       4
 *   4          5      5       0    <- no range: not monitored
 *
 * Four features are monitored. With FRH_BINS == 4 the position bins are
 * [0, .25) [.25, .5) [.5, .75) [.75, 1].
 */
#define MONITORED 4

/* Mutable so tests can check what the metric reads by reference and what it copies. */
static float scale_min[FRH_FEATURES];
static float scale_max[FRH_FEATURES];

struct frh_capture {
	bool present;
	uint32_t metric_id;
	uint32_t version;
	uint16_t num_rows;
	uint16_t num_cols;
	bool has_config;
	uint32_t counts[FRH_ROWS * FRH_BINS];
};

static bool frh_capture_cb(const nrf_edgeai_obsv_metric_snapshot_t *snap, void *user)
{
	struct frh_capture *cap = user;

	if (snap->metric_id != NRF_EDGEAI_OBSV_METRIC_ID_FEATURES_RANGE_HEALTH) {
		return true;
	}

	cap->present = true;
	cap->metric_id = snap->metric_id;
	cap->version = snap->version;
	cap->num_rows = snap->num_rows;
	cap->num_cols = snap->num_cols;
	cap->has_config = (snap->config != NULL);

	const size_t n = (size_t)snap->num_rows * snap->num_cols;

	zassert_true(n <= ARRAY_SIZE(cap->counts), "snapshot too large for capture buffer: %zu", n);
	zassert_equal(snap->counts_type, NRF_EDGEAI_OBSV_COUNTS_U32, "unexpected counts_type %d",
		      snap->counts_type);
	memcpy(cap->counts, snap->counts, n * sizeof(cap->counts[0]));

	return true;
}

static nrf_edgeai_obsv_core_t ctx;
/* The header holds a pointer: the buffer needs pointer alignment (8 on a 64-bit host). */
static uint32_t frh_buf[NRF_EDGEAI_OBSV_FRH_STORAGE_BYTES(FRH_FEATURES) / sizeof(uint32_t)]
	__aligned(sizeof(void *));
static nrf_edgeai_obsv_metric_t frh_metric;

static void frh_setup(void *fixture)
{
	ARG_UNUSED(fixture);

	const float mins[FRH_FEATURES] = {0.0f, -1.0f, 10.0f, 0.0f, 5.0f};
	const float maxs[FRH_FEATURES] = {1.0f, 1.0f, 20.0f, 4.0f, 5.0f};

	memcpy(scale_min, mins, sizeof(scale_min));
	memcpy(scale_max, maxs, sizeof(scale_max));

	const nrf_edgeai_obsv_model_info_t model = {
		.model_id = TEST_MODEL_ID,
		.num_classes = TEST_NUM_CLASSES,
		.version = TEST_MODEL_VERSION,
	};

	zassert_ok(nrf_edgeai_obsv_core_init(&ctx, &model));

	nrf_edgeai_obsv_metric_frh_create(&frh_metric, frh_buf, FRH_FEATURES, scale_min, scale_max);
	zassert_ok(nrf_edgeai_obsv_core_register(&ctx, &frh_metric, NULL));
}

/* Feed one feature vector of FRH_FEATURES entries on the FEATURES stream. */
static void feed(const float *feats)
{
	zassert_ok(nrf_edgeai_obsv_core_update_features(&ctx, feats, FRH_FEATURES));
}

static struct frh_capture capture(void)
{
	struct frh_capture cap = {0};

	zassert_ok(nrf_edgeai_obsv_core_for_each_metric(&ctx, frh_capture_cb, &cap));
	zassert_true(cap.present, "features range health snapshot not visited");

	return cap;
}

/* Bin counter at [row, col]. */
static uint32_t bin(const struct frh_capture *cap, uint16_t row, uint16_t col)
{
	return cap->counts[row * cap->num_cols + col];
}

/* Sum of one row's bins. */
static uint32_t row_total(const struct frh_capture *cap, uint16_t row)
{
	uint32_t sum = 0;

	for (uint16_t c = 0; c < cap->num_cols; c++) {
		sum += bin(cap, row, c);
	}
	return sum;
}

/* Bin of the oor_count row for K features out of range: bin 0 is K == 0, the rest
 * spread K = 1..FRH_FEATURES evenly (ceil).
 */
static uint16_t oor_bin(uint16_t k)
{
	const uint32_t b = ((uint32_t)k * (FRH_BINS - 1) + FRH_FEATURES - 1) / FRH_FEATURES;

	return (b < FRH_BINS) ? b : (FRH_BINS - 1);
}

ZTEST_SUITE(obsv_frh, NULL, NULL, frh_setup, NULL, NULL);

/* 2 x bin_num histograms, id 9, version 1, no config matrix. */
ZTEST(obsv_frh, test_snapshot_shape)
{
	struct frh_capture cap = capture();

	zassert_equal(cap.metric_id, NRF_EDGEAI_OBSV_METRIC_ID_FEATURES_RANGE_HEALTH);
	zassert_equal(cap.version, 1);
	zassert_equal(cap.num_rows, FRH_ROWS);
	zassert_equal(cap.num_cols, FRH_BINS);
	zassert_false(cap.has_config, "frh has nothing to configure on the wire");
}

/* Fresh metric reports all zeros. */
ZTEST(obsv_frh, test_initial_counts_zero)
{
	struct frh_capture cap = capture();

	for (uint16_t r = 0; r < FRH_ROWS; r++) {
		zassert_equal(row_total(&cap, r), 0);
	}
}

/*
 * In-range values land in the bin of their position, one count each, and the
 * frame counts in oor_count bin 0. Positions 0.125 / 0.375 / 0.625 / 0.875 are
 * the centres of the four bins. The unmonitored feature 4 is far outside its
 * (empty) range and must not count.
 */
ZTEST(obsv_frh, test_in_range_positions)
{
	const float feats[FRH_FEATURES] = {0.125f, -0.25f, 16.25f, 3.5f, 100.0f};

	feed(feats);

	struct frh_capture cap = capture();

	zassert_equal(bin(&cap, ROW_POSITION, 0), 1);
	zassert_equal(bin(&cap, ROW_POSITION, 1), 1);
	zassert_equal(bin(&cap, ROW_POSITION, 2), 1);
	zassert_equal(bin(&cap, ROW_POSITION, 3), 1);
	zassert_equal(row_total(&cap, ROW_POSITION), MONITORED);

	zassert_equal(bin(&cap, ROW_OOR_COUNT, 0), 1);
	zassert_equal(row_total(&cap, ROW_OOR_COUNT), 1);
}

/* Exactly min is bin 0 and exactly max is the top bin; neither is out of range. */
ZTEST(obsv_frh, test_range_edges_are_in_range)
{
	const float feats[FRH_FEATURES] = {0.0f, 1.0f, 10.0f, 4.0f, 5.0f};

	feed(feats);

	struct frh_capture cap = capture();

	zassert_equal(bin(&cap, ROW_POSITION, 0), 2, "min of feature 0 and 2");
	zassert_equal(bin(&cap, ROW_POSITION, FRH_BINS - 1), 2, "max of feature 1 and 3");
	zassert_equal(bin(&cap, ROW_OOR_COUNT, 0), 1, "edges are inside the range");
}

/*
 * Below the range counts in bin 0, above it in the top bin, and each one adds
 * to K: 2 features out of range -> oor_count bin 2.
 */
ZTEST(obsv_frh, test_out_of_range_clamps_and_counts)
{
	const float feats[FRH_FEATURES] = {-5.0f, 9.0f, 16.25f, 3.5f, 5.0f};

	feed(feats);

	struct frh_capture cap = capture();

	zassert_equal(bin(&cap, ROW_POSITION, 0), 1, "below min -> bin 0");
	zassert_equal(bin(&cap, ROW_POSITION, FRH_BINS - 1), 2, "above max -> top bin");
	zassert_equal(bin(&cap, ROW_POSITION, 2), 1);
	zassert_equal(row_total(&cap, ROW_POSITION), MONITORED);

	zassert_equal(bin(&cap, ROW_OOR_COUNT, oor_bin(2)), 1);
	zassert_equal(row_total(&cap, ROW_OOR_COUNT), 1);
}

/* oor_count bin 0 is only K == 0: a single feature out of range already leaves it. */
ZTEST(obsv_frh, test_oor_bin_zero_is_exactly_none)
{
	const float feats[FRH_FEATURES] = {2.0f, -0.25f, 16.25f, 3.5f, 5.0f};

	feed(feats);

	struct frh_capture cap = capture();

	zassert_equal(bin(&cap, ROW_OOR_COUNT, 0), 0, "K = 1 is not in bin 0");
	zassert_equal(bin(&cap, ROW_OOR_COUNT, oor_bin(1)), 1);
}

/* K near n (here 4 of 5 features) lands in the top oor_count bin. */
ZTEST(obsv_frh, test_oor_count_saturates)
{
	const float feats[FRH_FEATURES] = {-5.0f, 9.0f, 0.0f, 100.0f, 5.0f};

	feed(feats);

	struct frh_capture cap = capture();

	zassert_equal(bin(&cap, ROW_OOR_COUNT, FRH_BINS - 1), 1,
		      "all %d monitored features out of range -> top bin", MONITORED);
	zassert_equal(row_total(&cap, ROW_OOR_COUNT), 1);
}

/* +-infinity is out of range on the matching side. */
ZTEST(obsv_frh, test_infinity_is_out_of_range)
{
	const float feats[FRH_FEATURES] = {-INFINITY, INFINITY, 16.25f, 3.5f, 5.0f};

	feed(feats);

	struct frh_capture cap = capture();

	zassert_equal(bin(&cap, ROW_POSITION, 0), 1);
	zassert_equal(bin(&cap, ROW_POSITION, FRH_BINS - 1), 2);
	zassert_equal(bin(&cap, ROW_OOR_COUNT, oor_bin(2)), 1);
}

/* NaN is out of range, but is not counted on the position row. */
ZTEST(obsv_frh, test_nan_counts_as_out_of_range_only)
{
	const float feats[FRH_FEATURES] = {NAN, -0.25f, 16.25f, 3.5f, 5.0f};

	feed(feats);

	struct frh_capture cap = capture();

	zassert_equal(row_total(&cap, ROW_POSITION), MONITORED - 1, "NaN has no position");
	zassert_equal(bin(&cap, ROW_OOR_COUNT, oor_bin(1)), 1, "NaN is one out-of-range feature");
}

/* A feature with max <= min is not monitored, whatever its value. */
ZTEST(obsv_frh, test_unmonitored_feature_is_ignored)
{
	const float feats[FRH_FEATURES] = {0.125f, -0.25f, 16.25f, 3.5f, NAN};

	feed(feats);

	struct frh_capture cap = capture();

	zassert_equal(row_total(&cap, ROW_POSITION), MONITORED);
	zassert_equal(bin(&cap, ROW_OOR_COUNT, 0), 1);
}

/* Counters accumulate; every frame adds exactly one count to oor_count. */
ZTEST(obsv_frh, test_accumulates_over_frames)
{
	const float inside[FRH_FEATURES] = {0.125f, -0.25f, 16.25f, 3.5f, 5.0f};
	const float outside[FRH_FEATURES] = {2.0f, 5.0f, 16.25f, 3.5f, 5.0f};

	feed(inside);
	feed(inside);
	feed(outside);

	struct frh_capture cap = capture();

	zassert_equal(row_total(&cap, ROW_OOR_COUNT), 3);
	zassert_equal(bin(&cap, ROW_OOR_COUNT, 0), 2);
	zassert_equal(bin(&cap, ROW_OOR_COUNT, oor_bin(2)), 1);
	zassert_equal(row_total(&cap, ROW_POSITION), 3 * MONITORED);
}

/* The minimum table is read by reference, so it must stay valid after create. */
ZTEST(obsv_frh, test_min_table_is_read_by_reference)
{
	/* Feature 0 at 0.5 sits mid-range with min 0 -> bin 2; with min moved to 0.5 it
	 * is at the bottom of the range -> bin 0.
	 */
	scale_min[0] = 0.5f;

	const float feats[FRH_FEATURES] = {0.5f, 0.0f, 10.0f, 0.0f, 5.0f};

	feed(feats);

	struct frh_capture cap = capture();

	zassert_equal(bin(&cap, ROW_POSITION, 0), 3, "feature 0, 2 and 3 sit at their min");
	zassert_equal(bin(&cap, ROW_POSITION, 2), 1, "feature 1 is mid-range");
}

/* The range max - min is computed at create time; the max table is not kept. */
ZTEST(obsv_frh, test_max_table_is_not_kept)
{
	scale_max[0] = 100.0f;

	/* With the original range [0, 1] feature 0 is out of range (K = 2 with feature 1);
	 * with 100 it would be in (K = 1, a different oor_count bin).
	 */
	const float feats[FRH_FEATURES] = {2.0f, 5.0f, 16.25f, 3.5f, 5.0f};

	feed(feats);

	struct frh_capture cap = capture();

	zassert_equal(bin(&cap, ROW_OOR_COUNT, oor_bin(2)), 1,
		      "range was fixed when the metric was created");
}

/* reset() zeroes both rows. */
ZTEST(obsv_frh, test_reset_clears_histograms)
{
	const float feats[FRH_FEATURES] = {2.0f, -0.25f, 16.25f, 3.5f, 5.0f};

	feed(feats);
	zassert_ok(nrf_edgeai_obsv_core_reset(&ctx));

	struct frh_capture cap = capture();

	for (uint16_t r = 0; r < FRH_ROWS; r++) {
		zassert_equal(row_total(&cap, r), 0);
	}
}

/* The metric consumes FEATURES; a probability update must not touch it. */
ZTEST(obsv_frh, test_ignores_probs_stream)
{
	const float probs[TEST_NUM_CLASSES] = {0.25f, 0.25f, 0.25f, 0.25f};

	zassert_ok(nrf_edgeai_obsv_core_update_probs(&ctx, probs));

	struct frh_capture cap = capture();

	for (uint16_t r = 0; r < FRH_ROWS; r++) {
		zassert_equal(row_total(&cap, r), 0,
			      "FEATURES metric must ignore the PROBS stream");
	}
}
