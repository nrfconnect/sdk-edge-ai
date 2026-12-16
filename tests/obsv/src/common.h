/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#ifndef TEST_OBSV_COMMON_H
#define TEST_OBSV_COMMON_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <zephyr/ztest.h>

#include <nrf_edgeai_obsv/nrf_edgeai_obsv_core.h>

#define TEST_MODEL_ID	   7
#define TEST_MODEL_VERSION 1
#define TEST_NUM_CLASSES   CONFIG_NRF_EDGEAI_OBSV_MAX_CLASSES
#define TEST_NUM_BINS      CONFIG_NRF_EDGEAI_OBSV_CLASS_PRED_DIST_BIN_NUM

/* counts[] in test_metric_capture is sized for the largest possible captured
 * view: TM = MAX_CLASSES x MAX_CLASSES, and each half of the class predictions
 * distribution = MAX_CLASSES x BIN_NUM (the capture callback splits the merged
 * 2*MAX_CLASSES x BIN_NUM matrix into its two per-class views). If BIN_NUM ever
 * exceeds MAX_CLASSES the array would be too small.
 */
BUILD_ASSERT(TEST_NUM_BINS <= TEST_NUM_CLASSES,
	     "CLASS_PRED_DIST_BIN_NUM > MAX_CLASSES: enlarge counts[] in test_metric_capture");

/**
 * @brief Per-metric snapshot slot captured by tests.
 *
 * The library hands back a pointer into internal state via
 * nrf_edgeai_obsv_metric_snapshot_t. Tests copy the counters into a local
 * buffer so later updates do not invalidate the data under verification.
 */
struct test_metric_capture {
	bool present;
	uint32_t metric_id;
	uint32_t version;
	uint16_t num_rows;
	uint16_t num_cols;
	uint16_t config_rows;
	uint16_t config_cols;
	int32_t config[8];
	uint32_t counts[TEST_NUM_CLASSES * TEST_NUM_CLASSES];
};

/**
 * @brief Captured snapshots plus a count of visited entries.
 *
 * The class predictions distribution (id 2) is a 2*num_classes x bin_num matrix;
 * test_capture_cb() splits it into its two per-class views, @c probs_distribution
 * (the first num_classes rows) and @c class_streak (the last num_classes rows),
 * so each keeps the num_classes x bin_num shape the tests expect.
 */
struct test_snapshots {
	uint32_t visited;
	struct test_metric_capture probs_distribution;
	struct test_metric_capture class_streak;
	struct test_metric_capture transition_matrix;
};

/**
 * @brief for_each_metric callback that copies snapshots into
 *        @p user (a @c struct test_snapshots pointer) keyed by metric_id.
 */
bool test_capture_cb(const nrf_edgeai_obsv_metric_snapshot_t *snap, void *user);

#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_EPISODE_LC_HIST)
#if CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_LEN_PROFILE == NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_CUSTOM
/** @brief Length bounds the suites pass for the custom profile (defined in capture.c). */
extern const uint32_t test_elch_len_bounds[NRF_EDGEAI_OBSV_ELCH_LEN_BINS];
#define TEST_ELCH_LEN_BOUNDS test_elch_len_bounds
#else
/** @brief The standard profiles compute their bounds and take no table. */
#define TEST_ELCH_LEN_BOUNDS NULL
#endif
#endif

#endif /* TEST_OBSV_COMMON_H */
