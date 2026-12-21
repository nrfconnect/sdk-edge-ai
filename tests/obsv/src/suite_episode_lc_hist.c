/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#include "common.h"

#include <nrf_edgeai_obsv/nrf_edgeai_obsv_metrics.h>

/*
 * Episode length-confidence histogram (id 6). The suite runs once per length
 * profile and once with a flicker tolerance of 1 (testcase.yaml); the expected
 * lower bounds below are written out by hand, so the bit arithmetic of the
 * implementation is checked against them.
 */
#define LEN_BINS  NRF_EDGEAI_OBSV_ELCH_LEN_BINS
#define CONF_BINS NRF_EDGEAI_OBSV_ELCH_CONF_BINS
#define PROFILE   CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_LEN_PROFILE
#define TOL       CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_TOL
#define ROWS      (TEST_NUM_CLASSES * CONF_BINS)

BUILD_ASSERT(LEN_BINS == 8, "elch suite assumes 8 length bins");
BUILD_ASSERT(CONF_BINS == 4, "elch suite assumes 4 confidence bins");
BUILD_ASSERT(TEST_NUM_CLASSES == 4, "elch suite assumes 4 classes");
BUILD_ASSERT(TOL <= 1, "elch suite covers TOL = 0 and TOL = 1");

#if PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_LINEAR
#if CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_LINEAR_TOP_BIN == 20
/* 8 bins covering 20 inferences: width ceil(20 / 8) = 3. */
static const uint32_t expected_bounds[LEN_BINS] = {1, 4, 7, 10, 13, 16, 19, 22};
#else
static const uint32_t expected_bounds[LEN_BINS] = {1, 2, 3, 4, 5, 6, 7, 8};
#endif
#elif PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_UNIVERSAL
static const uint32_t expected_bounds[LEN_BINS] = {1, 2, 3, 4, 6, 8, 12, 16};
#elif PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_OCTAVE
static const uint32_t expected_bounds[LEN_BINS] = {1, 2, 4, 8, 16, 32, 64, 128};
#else
/* The custom profile: the table the suites pass to create() (capture.c). */
static const uint32_t expected_bounds[LEN_BINS] = {1, 2, 3, 5, 8, 12, 16, 64};
#endif

static nrf_edgeai_obsv_core_t ctx;
static uint32_t elch_buf[NRF_EDGEAI_OBSV_ELCH_STORAGE_BYTES(TEST_NUM_CLASSES) / sizeof(uint32_t)];
static nrf_edgeai_obsv_metric_t elch_metric;
static uint32_t cpd_buf[NRF_EDGEAI_OBSV_CPD_STORAGE_BYTES(TEST_NUM_CLASSES) / sizeof(uint32_t)];
static nrf_edgeai_obsv_metric_t cpd_metric;

struct elch_capture {
	bool present;
	uint32_t version;
	uint16_t num_rows;
	uint16_t num_cols;
	uint16_t config_rows;
	uint16_t config_cols;
	int32_t config[NRF_EDGEAI_OBSV_ELCH_CFG_COUNT];
	uint16_t counts[ROWS][LEN_BINS];
	/* Completed cpd streaks per class (rows [N, 2N) of the class predictions distribution). */
	uint32_t cpd_streaks[TEST_NUM_CLASSES];
};

static bool elch_capture_cb(const nrf_edgeai_obsv_metric_snapshot_t *snap, void *user)
{
	struct elch_capture *cap = user;

	if (snap->metric_id == NRF_EDGEAI_OBSV_METRIC_ID_EPISODE_LC_HIST) {
		zassert_equal(snap->num_rows, ROWS);
		zassert_equal(snap->num_cols, LEN_BINS);
		zassert_not_null(snap->config);
		zassert_equal((size_t)snap->config_rows * snap->config_cols,
			      ARRAY_SIZE(cap->config));
		cap->present = true;
		cap->version = snap->version;
		cap->num_rows = snap->num_rows;
		cap->num_cols = snap->num_cols;
		cap->config_rows = snap->config_rows;
		cap->config_cols = snap->config_cols;
		memcpy(cap->config, snap->config, sizeof(cap->config));
		zassert_equal(snap->counts_type, NRF_EDGEAI_OBSV_COUNTS_U16,
			      "elch counters must be uint16_t");
		memcpy(cap->counts, snap->counts16, sizeof(cap->counts));
	} else if (snap->metric_id == NRF_EDGEAI_OBSV_METRIC_ID_CLASS_PRED_DIST) {
		const uint16_t n = snap->num_rows / 2U;

		zassert_equal(snap->counts_type, NRF_EDGEAI_OBSV_COUNTS_U32);
		for (uint16_t c = 0; c < n; c++) {
			for (uint16_t b = 0; b < snap->num_cols; b++) {
				cap->cpd_streaks[c] +=
					snap->counts[(size_t)(n + c) * snap->num_cols + b];
			}
		}
	}
	return true;
}

static void elch_setup(void *fixture)
{
	ARG_UNUSED(fixture);

	const nrf_edgeai_obsv_model_info_t model = {
		.model_id = TEST_MODEL_ID,
		.num_classes = TEST_NUM_CLASSES,
		.version = TEST_MODEL_VERSION,
	};

	zassert_ok(nrf_edgeai_obsv_core_init(&ctx, &model));

	nrf_edgeai_obsv_metric_elch_create(&elch_metric, elch_buf, TEST_NUM_CLASSES,
					   TEST_ELCH_LEN_BOUNDS);
	zassert_ok(nrf_edgeai_obsv_core_register(&ctx, &elch_metric, NULL));
	nrf_edgeai_obsv_metric_cpd_create(&cpd_metric, cpd_buf, TEST_NUM_CLASSES);
	zassert_ok(nrf_edgeai_obsv_core_register(&ctx, &cpd_metric, NULL));
}

/* One inference: @p cls at probability @p p (> 0.25, so it is the argmax), the rest even. */
static void infer(uint16_t cls, float p)
{
	float probs[TEST_NUM_CLASSES];
	const float rest = (1.0f - p) / (float)(TEST_NUM_CLASSES - 1);

	for (uint16_t i = 0; i < TEST_NUM_CLASSES; i++) {
		probs[i] = rest;
	}
	probs[cls] = p;
	zassert_ok(nrf_edgeai_obsv_core_update_probs(&ctx, probs));
}

/* @p len inferences of @p cls, all at probability @p p. */
static void run(uint16_t cls, float p, uint32_t len)
{
	for (uint32_t i = 0; i < len; i++) {
		infer(cls, p);
	}
}

/* End the running episode: TOL + 1 inferences of another class @p cls run out the
 * tolerance, and start an episode of @p cls that keeps running.
 */
static void close_with(uint16_t cls)
{
	run(cls, 0.9f, TOL + 1U);
}

static struct elch_capture capture(void)
{
	struct elch_capture cap = {0};

	zassert_ok(nrf_edgeai_obsv_core_for_each_metric(&ctx, elch_capture_cb, &cap));
	zassert_true(cap.present, "episode length-confidence histogram snapshot not visited");
	return cap;
}

static uint32_t total(const struct elch_capture *cap)
{
	uint32_t sum = 0;

	for (uint16_t r = 0; r < ROWS; r++) {
		for (uint16_t b = 0; b < LEN_BINS; b++) {
			sum += cap->counts[r][b];
		}
	}
	return sum;
}

static uint32_t class_total(const struct elch_capture *cap, uint16_t cls)
{
	uint32_t sum = 0;

	for (uint16_t k = 0; k < CONF_BINS; k++) {
		for (uint16_t b = 0; b < LEN_BINS; b++) {
			sum += cap->counts[cls * CONF_BINS + k][b];
		}
	}
	return sum;
}

/* The bin a length falls in, from the expected bounds: the last bound not above it. */
static uint16_t expected_len_bin(uint32_t len)
{
	uint16_t bin = 0;

	for (uint16_t i = 0; i < LEN_BINS; i++) {
		if (expected_bounds[i] <= len) {
			bin = i;
		}
	}
	return bin;
}

static uint32_t cell(const struct elch_capture *cap, uint16_t cls, uint16_t conf_bin,
		     uint16_t len_bin)
{
	return cap->counts[cls * CONF_BINS + conf_bin][len_bin];
}

ZTEST_SUITE(obsv_elch, NULL, NULL, elch_setup, NULL, NULL);

/* Snapshot shape and identity: (classes * CONF_BINS) x LEN_BINS, id 6, version 1, empty. */
ZTEST(obsv_elch, test_snapshot_shape)
{
	struct elch_capture cap = capture();

	zassert_equal(NRF_EDGEAI_OBSV_METRIC_ID_EPISODE_LC_HIST, 6);
	zassert_equal(cap.version, 1);
	zassert_equal(cap.num_rows, ROWS);
	zassert_equal(cap.num_cols, LEN_BINS);
	zassert_equal(total(&cap), 0);
}

/* The config row carries the length profile, the tolerance and every lower bound. */
ZTEST(obsv_elch, test_snapshot_reports_config)
{
	struct elch_capture cap = capture();

	zassert_equal(cap.config_rows, 1);
	zassert_equal(cap.config_cols, NRF_EDGEAI_OBSV_ELCH_CFG_COUNT);
	zassert_equal(cap.config[NRF_EDGEAI_OBSV_ELCH_CFG_LEN_PROFILE], PROFILE);
	zassert_equal(cap.config[NRF_EDGEAI_OBSV_ELCH_CFG_TOL], TOL);
	for (uint16_t i = 0; i < LEN_BINS; i++) {
		zassert_equal(cap.config[NRF_EDGEAI_OBSV_ELCH_CFG_LEN_BOUNDS + i],
			      (int32_t)expected_bounds[i], "bound %u", i);
	}
}

/* Custom profile: create() copies the bounds, so the caller's table need not outlive the
 * call. The table is overwritten after create(); bins and the config row keep the original.
 */
ZTEST(obsv_elch, test_custom_bounds_copied_at_create)
{
#if PROFILE != NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_CUSTOM
	ztest_test_skip();
#else
	const nrf_edgeai_obsv_model_info_t model = {
		.model_id = TEST_MODEL_ID,
		.num_classes = TEST_NUM_CLASSES,
		.version = TEST_MODEL_VERSION,
	};
	uint32_t bounds[LEN_BINS];

	memcpy(bounds, test_elch_len_bounds, sizeof(bounds));
	zassert_ok(nrf_edgeai_obsv_core_init(&ctx, &model));
	nrf_edgeai_obsv_metric_elch_create(&elch_metric, elch_buf, TEST_NUM_CLASSES, bounds);
	zassert_ok(nrf_edgeai_obsv_core_register(&ctx, &elch_metric, NULL));
	/* Every bound UINT32_MAX: read live, any episode would land in bin 0. */
	memset(bounds, 0xFF, sizeof(bounds));

	run(0, 0.9f, 5); /* Bounds 1, 2, 3, 5, ...: length 5 is bin 3. */
	close_with(1);

	struct elch_capture cap = capture();

	zassert_equal(cell(&cap, 0, CONF_BINS - 1, 3), 1);
	zassert_equal(total(&cap), 1);
	for (uint16_t i = 0; i < LEN_BINS; i++) {
		zassert_equal(cap.config[NRF_EDGEAI_OBSV_ELCH_CFG_LEN_BOUNDS + i],
			      (int32_t)expected_bounds[i], "bound %u", i);
	}
#endif
}

/* The episode still running at snapshot time is not counted. */
ZTEST(obsv_elch, test_running_episode_not_counted)
{
	run(0, 0.9f, 5);

	struct elch_capture cap = capture();

	zassert_equal(total(&cap), 0);
}

/* A change of class ends the episode: one count, in its class, confidence and length cell. */
ZTEST(obsv_elch, test_completed_episode_counted_once)
{
	run(2, 0.9f, 3);
	close_with(1);

	struct elch_capture cap = capture();

	zassert_equal(cell(&cap, 2, CONF_BINS - 1, expected_len_bin(3)), 1);
	zassert_equal(total(&cap), 1);
}

/* Every bin edge: an episode of a bin's lower bound and one of the inference before it. */
ZTEST(obsv_elch, test_length_bin_edges)
{
	for (uint16_t i = 0; i < LEN_BINS; i++) {
		const uint32_t lens[2] = {expected_bounds[i], expected_bounds[i] - 1U};

		for (uint16_t k = 0; k < 2; k++) {
			if (lens[k] == 0U) {
				continue;
			}
			zassert_ok(nrf_edgeai_obsv_core_reset(&ctx));
			run(0, 0.9f, lens[k]);
			close_with(1);

			struct elch_capture cap = capture();
			const uint16_t bin = (k == 0) ? i : (uint16_t)(i - 1U);

			zassert_equal(cell(&cap, 0, CONF_BINS - 1, bin), 1,
				      "length %u must land in bin %u", lens[k], bin);
			zassert_equal(total(&cap), 1, "length %u", lens[k]);
		}
	}
}

/* Episodes longer than the last bound stay in the last, open-ended bin. */
ZTEST(obsv_elch, test_overflow_bin)
{
	run(0, 0.9f, expected_bounds[LEN_BINS - 1] * 3U);
	close_with(1);

	struct elch_capture cap = capture();

	zassert_equal(cell(&cap, 0, CONF_BINS - 1, LEN_BINS - 1), 1);
}

/*
 * Confidence bins are [k/4, (k+1)/4), lower edge included, and a mean of 1 lands
 * in the last bin. The pairs below have exact float means on the edges:
 * (0.6f + 0.9f) / 2 == 0.75 and (0.3f + 0.7f) / 2 == 0.5. With TOL = 1 the first
 * frame of each new class is bridged and then carried into its episode, so every
 * episode keeps all its frames.
 */
ZTEST(obsv_elch, test_confidence_bins)
{
	infer(0, 0.6f);
	infer(0, 0.9f); /* mean 0.75 -> bin 3 */
	infer(1, 0.3f);
	infer(1, 0.7f);  /* mean 0.5 -> bin 2 */
	run(2, 0.3f, 3); /* mean 0.3 -> bin 1 */
	run(3, 1.0f, 2); /* mean 1 -> bin 3 */
	close_with(0);

	struct elch_capture cap = capture();
	const uint16_t two = expected_len_bin(2);

	zassert_equal(cell(&cap, 0, 3, two), 1, "mean 0.75 must land in bin 3");
	zassert_equal(cell(&cap, 1, 2, two), 1, "mean 0.5 must land in bin 2");
	zassert_equal(cell(&cap, 2, 1, expected_len_bin(3)), 1, "mean 0.3 must land in bin 1");
	zassert_equal(cell(&cap, 3, 3, two), 1, "mean 1 must land in the last bin");
	zassert_equal(total(&cap), 4);
}

/* The bin is that of the mean over the whole episode, not of its first or last frame. */
ZTEST(obsv_elch, test_confidence_is_episode_mean)
{
	/* 0.95 then 3 x 0.3: mean 0.4625 -> bin 1, though the first frame is in bin 3. */
	infer(0, 0.95f);
	run(0, 0.3f, 3);
	close_with(1);

	struct elch_capture cap = capture();

	zassert_equal(cell(&cap, 0, 1, expected_len_bin(4)), 1);
	zassert_equal(total(&cap), 1);
}

/* A long episode keeps its mean: 2000 frames alternating 0.6f and 0.9f, mean 0.75. */
ZTEST(obsv_elch, test_long_episode_mean_not_rounded)
{
	for (int i = 0; i < 1000; i++) {
		infer(0, 0.6f);
		infer(0, 0.9f);
	}
	close_with(1);

	struct elch_capture cap = capture();

	zassert_equal(cell(&cap, 0, 3, expected_len_bin(2000)), 1,
		      "mean 0.75 over 2000 frames must stay in bin 3");
	zassert_equal(total(&cap), 1);
}

/*
 * A single mismatching frame inside an episode of class 0 at 0.8. With TOL = 0 it
 * splits the episode in two and is an episode of its own. With TOL = 1 it is bridged:
 * one episode of 6 frames whose mean stays 0.8 (bin 3), because the bridged frame
 * (class 1 at 0.3) is counted neither into the length nor into the mean.
 */
ZTEST(obsv_elch, test_single_frame_dropout)
{
	run(0, 0.8f, 3);
	infer(1, 0.3f);
	run(0, 0.8f, 3);
	close_with(2);

	struct elch_capture cap = capture();

	if (TOL == 0) {
		zassert_equal(cell(&cap, 0, 3, expected_len_bin(3)), 2, "A A A | B | A A A");
		zassert_equal(cell(&cap, 1, 1, 0), 1, "B lasted one inference at 0.3");
		zassert_equal(total(&cap), 3);
	} else {
		zassert_equal(cell(&cap, 0, 3, expected_len_bin(6)), 1,
			      "one episode of 6, mean 0.8, the bridged frame not counted");
		zassert_equal(total(&cap), 1);
	}
}

/*
 * With TOL = 1, the bridged frame of the class that breaks the episode starts that
 * class's new episode, with its probability: 0.3 (bridged) then 1.0 (breaking) is one
 * episode of 2 frames at mean 0.65 (bin 2), not one of 1 frame at 1.0.
 */
ZTEST(obsv_elch, test_bridged_run_starts_next_episode)
{
	if (TOL != 1) {
		ztest_test_skip();
	}

	run(0, 0.9f, 3);
	infer(1, 0.3f);
	infer(1, 1.0f);
	close_with(2);

	struct elch_capture cap = capture();

	zassert_equal(cell(&cap, 0, 3, expected_len_bin(3)), 1);
	zassert_equal(cell(&cap, 1, 2, expected_len_bin(2)), 1,
		      "the bridged frame counts into the new episode, length and mean");
	zassert_equal(total(&cap), 2);
}

/* A cell stops at UINT16_MAX instead of wrapping; its neighbours keep counting. */
ZTEST(obsv_elch, test_cell_saturates_at_u16_max)
{
	const uint32_t episodes = UINT16_MAX + 5U;

	/* Alternating runs of 2 > TOL frames: every run is one episode of length 2. */
	for (uint32_t i = 0; i < episodes; i++) {
		run(0, 0.9f, 2);
		run(1, 0.9f, 2);
	}
	close_with(2);

	struct elch_capture cap = capture();
	const uint16_t two = expected_len_bin(2);

	zassert_equal(cell(&cap, 0, CONF_BINS - 1, two), UINT16_MAX, "class 0 cell must saturate");
	zassert_equal(cell(&cap, 1, CONF_BINS - 1, two), UINT16_MAX, "class 1 cell must saturate");
	zassert_equal(class_total(&cap, 2), 0, "the closing episode of class 2 is still running");
}

/* reset() zeroes the counters and drops the running episode. */
ZTEST(obsv_elch, test_reset_clears_counters_and_running_episode)
{
	run(0, 0.9f, 3);
	close_with(1);

	struct elch_capture cap = capture();

	zassert_equal(total(&cap), 1, "sanity: one episode before reset");

	run(1, 0.9f, 4); /* class 1 keeps running */
	zassert_ok(nrf_edgeai_obsv_core_reset(&ctx));
	cap = capture();
	zassert_equal(total(&cap), 0, "reset must zero the counters");

	run(1, 0.9f, 2);
	close_with(2);
	cap = capture();
	zassert_equal(cell(&cap, 1, CONF_BINS - 1, expected_len_bin(2)), 1,
		      "the episode after reset is counted from the reset, not from before it");
	zassert_equal(total(&cap), 1);
}

/*
 * Same stream into elch and cpd. With equal tolerances both follow the same episode
 * rule, so per class they count the same episodes.
 */
ZTEST(obsv_elch, test_class_totals_match_cpd_streaks)
{
	if (TOL != CONFIG_NRF_EDGEAI_OBSV_CLASS_PRED_DIST_STREAK_TOL) {
		ztest_test_skip();
	}

	uint32_t state = 4242U;
	uint16_t cls = 0;

	for (int i = 0; i < 2000; i++) {
		state = state * 1103515245U + 12345U;
		const uint32_t r = (state >> 16) & 0x7FFFU;
		uint16_t out = cls;

		if (r % 7U == 0U) {
			cls = (uint16_t)((r >> 3) % TEST_NUM_CLASSES);
		} else if (r % 11U == 0U) {
			/* A one-frame dropout to another class. */
			out = (uint16_t)((cls + 1U + (r >> 5) % (TEST_NUM_CLASSES - 1U)) %
					 TEST_NUM_CLASSES);
		}
		infer(out, 0.3f + (float)(r % 70U) / 100.0f);
	}

	struct elch_capture cap = capture();
	uint32_t episodes = 0;

	for (uint16_t c = 0; c < TEST_NUM_CLASSES; c++) {
		zassert_equal(class_total(&cap, c), cap.cpd_streaks[c],
			      "class %u: elch %u != cpd streaks %u", c, class_total(&cap, c),
			      cap.cpd_streaks[c]);
		episodes += class_total(&cap, c);
	}
	zassert_true(episodes > 100, "the stream must exercise many episodes (%u)", episodes);
}
