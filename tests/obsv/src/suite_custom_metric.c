/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

/**
 * @file suite_custom_metric.c
 * @brief Tests for application-defined metrics (not the stock probs / TM descriptors).
 */

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <zephyr/ztest.h>
#include <zephyr/ztest_error_hook.h>

#include "common.h"

/** Outside the built-in metric ID range. */
#define CUSTOM_METRIC_ID  100U
#define CUSTOM_METRIC_VER 1U

static nrf_edgeai_obsv_core_t ctx;

static const nrf_edgeai_obsv_model_info_t test_model = {
	.model_id = TEST_MODEL_ID,
	.num_classes = TEST_NUM_CLASSES,
	.version = TEST_MODEL_VERSION,
};

static uint32_t custom_counter;
static uint32_t custom_shadow[1];

static void custom_init(const void *cfg, void *priv)
{
	ARG_UNUSED(cfg);
	ARG_UNUSED(priv);
	custom_counter = 0U;
}

static void custom_clear(void *priv)
{
	ARG_UNUSED(priv);
	custom_counter = 0U;
}

static void custom_update(const float *p_probs, uint16_t n,
			  const nrf_edgeai_obsv_probs_info_t *p_info, void *priv)
{
	ARG_UNUSED(p_probs);
	ARG_UNUSED(n);
	ARG_UNUSED(p_info);
	ARG_UNUSED(priv);
	custom_counter++;
}

static void custom_snapshot(nrf_edgeai_obsv_metric_snapshot_t *out, void *priv)
{
	ARG_UNUSED(priv);
	custom_shadow[0] = custom_counter;

	out->metric_id = CUSTOM_METRIC_ID;
	out->version = CUSTOM_METRIC_VER;
	out->num_rows = 1U;
	out->num_cols = 1U;
	out->counts_type = NRF_EDGEAI_OBSV_COUNTS_U32;
	out->counts = custom_shadow;
}

static nrf_edgeai_obsv_metric_t custom_metric = {
	.init = custom_init,
	.update_probs = custom_update,
	.clear = custom_clear,
	.finalize = NULL,
	.snapshot = custom_snapshot,
	.priv = NULL,
	.p_next = NULL,
};

/* Built-in metric instance for this test suite. */
static uint32_t custom_suite_pd_buf[NRF_EDGEAI_OBSV_CPD_STORAGE_BYTES(TEST_NUM_CLASSES) /
				    sizeof(uint32_t)];
static nrf_edgeai_obsv_metric_t custom_suite_pd;

static void custom_before(void *fixture)
{
	ARG_UNUSED(fixture);
	memset(&ctx, 0, sizeof(ctx));
	nrf_edgeai_obsv_core_init(&ctx, &test_model);
	nrf_edgeai_obsv_metric_cpd_create(&custom_suite_pd, custom_suite_pd_buf, TEST_NUM_CLASSES);
}

ZTEST_SUITE(obsv_custom_metric, NULL, NULL, custom_before, NULL, NULL);

struct verify_custom_user {
	bool ok;
};

static bool verify_custom_snap_cb(const nrf_edgeai_obsv_metric_snapshot_t *snap, void *user)
{
	struct verify_custom_user *v = user;

	zassert_equal(snap->metric_id, CUSTOM_METRIC_ID);
	zassert_equal(snap->version, CUSTOM_METRIC_VER);
	zassert_equal(snap->num_rows, 1U);
	zassert_equal(snap->num_cols, 1U);
	zassert_equal(snap->counts_type, NRF_EDGEAI_OBSV_COUNTS_U32);
	zassert_equal(snap->counts[0], 2U);
	/* A metric that sets no config must read as "none": the core zeroes the snapshot. */
	zassert_is_null(snap->config);
	zassert_equal(snap->config_rows, 0U);
	v->ok = true;
	return true;
}

ZTEST(obsv_custom_metric, test_register_update_snapshot)
{
	zassert_equal(nrf_edgeai_obsv_core_register(&ctx, &custom_metric, NULL), 0);
	zassert_equal(ctx.num_metrics, 1U);

	const float probs[TEST_NUM_CLASSES] = {0.25f, 0.25f, 0.25f, 0.25f};

	nrf_edgeai_obsv_core_update_probs(&ctx, probs);
	nrf_edgeai_obsv_core_update_probs(&ctx, probs);

	zassert_equal(ctx.num_inferences, 2U);

	struct verify_custom_user vu = {.ok = false};

	zassert_equal(nrf_edgeai_obsv_core_for_each_metric(&ctx, verify_custom_snap_cb, &vu), 0);
	zassert_true(vu.ok, "custom metric snapshot not observed");
}

struct dual_verify {
	bool saw_probs;
	bool saw_custom;
};

static bool dual_capture_cb(const nrf_edgeai_obsv_metric_snapshot_t *snap, void *user)
{
	struct dual_verify *v = user;

	if (snap->metric_id == NRF_EDGEAI_OBSV_METRIC_ID_CLASS_PRED_DIST) {
		v->saw_probs = true;
	} else if (snap->metric_id == CUSTOM_METRIC_ID) {
		zassert_equal(snap->counts_type, NRF_EDGEAI_OBSV_COUNTS_U32);
		zassert_equal(snap->counts[0], 1U);
		v->saw_custom = true;
	}
	return true;
}

ZTEST(obsv_custom_metric, test_custom_alongside_builtin)
{
	zassert_equal(nrf_edgeai_obsv_core_register(&ctx, &custom_suite_pd, NULL), 0);
	zassert_equal(nrf_edgeai_obsv_core_register(&ctx, &custom_metric, NULL), 0);
	zassert_equal(ctx.num_metrics, 2U);

	const float probs[TEST_NUM_CLASSES] = {0.25f, 0.25f, 0.25f, 0.25f};

	nrf_edgeai_obsv_core_update_probs(&ctx, probs);

	zassert_equal(ctx.num_inferences, 1U);

	struct dual_verify dv = {
		.saw_probs = false,
		.saw_custom = false,
	};

	zassert_equal(nrf_edgeai_obsv_core_for_each_metric(&ctx, dual_capture_cb, &dv), 0);
	zassert_true(dv.saw_probs, "built-in probs metric missing from traversal");
	zassert_true(dv.saw_custom, "custom metric missing from traversal");
}

static bool read_custom_snap_after_reset_cb(const nrf_edgeai_obsv_metric_snapshot_t *snap,
					    void *user)
{
	bool *zero_snap = user;

	if (snap->metric_id == CUSTOM_METRIC_ID) {
		zassert_equal(snap->counts_type, NRF_EDGEAI_OBSV_COUNTS_U32);
		*zero_snap = (snap->counts[0] == 0U);
	}
	return true;
}

ZTEST(obsv_custom_metric, test_reset_reinitializes_custom)
{
	zassert_equal(nrf_edgeai_obsv_core_register(&ctx, &custom_metric, NULL), 0);

	const float probs[TEST_NUM_CLASSES] = {0.25f, 0.25f, 0.25f, 0.25f};

	nrf_edgeai_obsv_core_update_probs(&ctx, probs);
	zassert_equal(custom_counter, 1U);

	zassert_equal(nrf_edgeai_obsv_core_reset(&ctx), 0);

	bool zero_snap = false;
	int fe_ret = nrf_edgeai_obsv_core_for_each_metric(&ctx, read_custom_snap_after_reset_cb,
							  &zero_snap);

	zassert_equal(fe_ret, 0);
	zassert_true(zero_snap, "reset did not re-init custom metric counters");
}

/* A snapshot that leaves counts_type unset (NONE) trips the core's assert. */
static void untyped_snapshot(nrf_edgeai_obsv_metric_snapshot_t *out, void *priv)
{
	ARG_UNUSED(priv);
	custom_shadow[0] = custom_counter;

	out->metric_id = CUSTOM_METRIC_ID;
	out->version = CUSTOM_METRIC_VER;
	out->num_rows = 1U;
	out->num_cols = 1U;
	out->counts = custom_shadow;
}

static bool never_called_cb(const nrf_edgeai_obsv_metric_snapshot_t *snap, void *user)
{
	ARG_UNUSED(snap);
	ARG_UNUSED(user);
	ztest_test_fail();
	return false;
}

ZTEST(obsv_custom_metric, test_untyped_counts_assert)
{
	static nrf_edgeai_obsv_metric_t untyped_metric = {
		.snapshot = untyped_snapshot,
	};

	zassert_equal(nrf_edgeai_obsv_core_register(&ctx, &untyped_metric, NULL), 0);

	/* The __ASSERT ends this thread, and the test passes; reaching the end fails it. */
	ztest_set_assert_valid(true);
	(void)nrf_edgeai_obsv_core_for_each_metric(&ctx, never_called_cb, NULL);
	ztest_test_fail();
}

/* A metric that records which stream callbacks it got, and the probability info. */
static uint32_t probs_calls;
static uint32_t feats_calls;
static uint16_t feats_last_n;
static nrf_edgeai_obsv_probs_info_t info_last;

static void stream_update_probs(const float *p_probs, uint16_t n,
				const nrf_edgeai_obsv_probs_info_t *p_info, void *priv)
{
	ARG_UNUSED(p_probs);
	ARG_UNUSED(n);
	ARG_UNUSED(priv);
	info_last = *p_info;
	probs_calls++;
}

static void stream_update_features(const float *p_feats, uint16_t n, void *priv)
{
	ARG_UNUSED(p_feats);
	ARG_UNUSED(priv);
	feats_last_n = n;
	feats_calls++;
}

static nrf_edgeai_obsv_metric_t stream_metric;

static void stream_metric_setup(bool probs, bool feats)
{
	probs_calls = 0U;
	feats_calls = 0U;
	feats_last_n = 0U;
	memset(&info_last, 0, sizeof(info_last));
	stream_metric = (nrf_edgeai_obsv_metric_t){
		.update_probs = probs ? stream_update_probs : NULL,
		.update_features = feats ? stream_update_features : NULL,
		.snapshot = custom_snapshot,
	};
}

/* Feed one probability vector and one 2-element feature vector. */
static void feed_both_streams(void)
{
	const float probs[TEST_NUM_CLASSES] = {0.25f, 0.25f, 0.25f, 0.25f};
	const float feats[2] = {1.0f, 2.0f};

	nrf_edgeai_obsv_core_update_probs(&ctx, probs);
	nrf_edgeai_obsv_core_update_features(&ctx, feats, 2U);
}

static void check_info(const float *probs, uint16_t cls, float top1, float top2)
{
	nrf_edgeai_obsv_core_update_probs(&ctx, probs);
	zassert_equal(info_last.cls, cls);
	zassert_true(info_last.top1 == top1, "top1 %f, expected %f", (double)info_last.top1,
		     (double)top1);
	zassert_true(info_last.top2 == top2, "top2 %f, expected %f", (double)info_last.top2,
		     (double)top2);
}

BUILD_ASSERT(TEST_NUM_CLASSES == 4, "the probs_info vectors assume 4 classes");

ZTEST(obsv_custom_metric, test_update_probs_info)
{
	stream_metric_setup(true, false);
	zassert_equal(nrf_edgeai_obsv_core_register(&ctx, &stream_metric, NULL), 0);

	const float mid[] = {0.1f, 0.6f, 0.2f, 0.1f};
	const float first[] = {0.7f, 0.1f, 0.15f, 0.05f};
	const float last[] = {0.1f, 0.2f, 0.3f, 0.4f};
	const float tie[] = {0.1f, 0.4f, 0.1f, 0.4f};

	check_info(mid, 1U, 0.6f, 0.2f);
	check_info(first, 0U, 0.7f, 0.15f);
	check_info(last, 3U, 0.4f, 0.3f);
	/* First of equal maxima wins; the other maximum is the runner-up. */
	check_info(tie, 1U, 0.4f, 0.4f);
	zassert_equal(probs_calls, 4U);
}

ZTEST(obsv_custom_metric, test_streams_route_by_callback)
{
	/* Probabilities only: the feature stream is not delivered. */
	stream_metric_setup(true, false);
	zassert_equal(nrf_edgeai_obsv_core_register(&ctx, &stream_metric, NULL), 0);
	feed_both_streams();
	zassert_equal(probs_calls, 1U);
	zassert_equal(feats_calls, 0U);
	zassert_equal(nrf_edgeai_obsv_core_deregister(&ctx, &stream_metric), 0);

	/* Features only: the probability stream is not delivered. */
	stream_metric_setup(false, true);
	zassert_equal(nrf_edgeai_obsv_core_register(&ctx, &stream_metric, NULL), 0);
	feed_both_streams();
	zassert_equal(probs_calls, 0U);
	zassert_equal(feats_calls, 1U);
	zassert_equal(feats_last_n, 2U);
	zassert_equal(nrf_edgeai_obsv_core_deregister(&ctx, &stream_metric), 0);

	/* Both callbacks: one metric consumes both streams. */
	stream_metric_setup(true, true);
	zassert_equal(nrf_edgeai_obsv_core_register(&ctx, &stream_metric, NULL), 0);
	feed_both_streams();
	zassert_equal(probs_calls, 1U);
	zassert_equal(feats_calls, 1U);
}
