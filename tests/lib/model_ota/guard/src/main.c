/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#include <errno.h>

#include <zephyr/kernel.h>
#include <zephyr/ztest.h>
#include <zephyr/ztest_error_hook.h>

#include <model_ota/model_ota_guard.h>

#include "model_ota_guard_internal.h"

#define RELEASE_DELAY_MS (CONFIG_MODEL_OTA_GUARD_DRAIN_TIMEOUT_MS / 2)

/* One tick for the timeout round-up, plus a margin for waking the waiting thread. */
#define DELAY_MARGIN_MS       2
#define DELAY_TOLERANCE_TICKS (k_ms_to_ticks_ceil64(DELAY_MARGIN_MS))

static void release_reader(struct k_work *work)
{
	ARG_UNUSED(work);

	model_ota_guard_release();
}

static K_WORK_DELAYABLE_DEFINE(release_work, release_reader);

static bool assert_caught;

static inline void assert_elapsed(int64_t start_ticks, uint32_t expected_ms)
{
	int64_t elapsed = k_uptime_ticks() - start_ticks;
	int64_t expected = k_ms_to_ticks_ceil64(expected_ms);

	zassert_between_inclusive(elapsed, expected, expected + DELAY_TOLERANCE_TICKS,
				  "elapsed %lld ticks, expected %lld", elapsed, expected);
}

void ztest_post_assert_fail_hook(void)
{
	assert_caught = true;
}

static void after(void *fixture)
{
	struct k_work_sync sync;

	ARG_UNUSED(fixture);

	k_work_cancel_delayable_sync(&release_work, &sync);
	ztest_set_assert_valid(false);
	assert_caught = false;
	model_ota_guard_tests_reset();
}

ZTEST_SUITE(model_ota_guard, NULL, NULL, NULL, after, NULL);

ZTEST(model_ota_guard, test_acquire_when_ready)
{
	zassert_ok(model_ota_guard_acquire());
	zassert_ok(model_ota_guard_acquire());
}

ZTEST(model_ota_guard, test_release_without_reader)
{
	ztest_set_assert_valid(true);

	model_ota_guard_release();

	zassert_true(assert_caught);
}

ZTEST(model_ota_guard, test_update_blocks_readers)
{
	zassume_ok(model_ota_guard_begin_update());

	zassert_equal(model_ota_guard_acquire(), -EBUSY);
}

ZTEST(model_ota_guard, test_abort_update_permits_readers)
{
	zassume_ok(model_ota_guard_begin_update());

	model_ota_guard_abort_update();

	zassert_ok(model_ota_guard_acquire());
}

ZTEST(model_ota_guard, test_update_waits_for_reader)
{
	int64_t start;

	zassume_ok(model_ota_guard_acquire());
	start = k_uptime_ticks();
	k_work_schedule(&release_work, K_MSEC(RELEASE_DELAY_MS));

	zassert_ok(model_ota_guard_begin_update());
	assert_elapsed(start, RELEASE_DELAY_MS);
}

ZTEST(model_ota_guard, test_update_drain_timeout_with_reader_left)
{
	zassume_ok(model_ota_guard_acquire());
	zassume_ok(model_ota_guard_acquire());
	k_work_schedule(&release_work, K_MSEC(RELEASE_DELAY_MS));

	zassert_equal(model_ota_guard_begin_update(), -EBUSY);
}

ZTEST(model_ota_guard, test_update_drain_timeout)
{
	int64_t start;

	zassume_ok(model_ota_guard_acquire());

	start = k_uptime_ticks();
	zassert_equal(model_ota_guard_begin_update(), -EBUSY);
	assert_elapsed(start, CONFIG_MODEL_OTA_GUARD_DRAIN_TIMEOUT_MS);
	zassert_equal(model_ota_guard_acquire(), -EBUSY);
}

ZTEST(model_ota_guard, test_begin_update_when_active)
{
	zassume_ok(model_ota_guard_begin_update());

	zassert_equal(model_ota_guard_begin_update(), -EALREADY);
	zassert_equal(model_ota_guard_acquire(), -EBUSY);
}

ZTEST(model_ota_guard, test_check_drained_with_active_reader)
{
	zassume_ok(model_ota_guard_acquire());
	zassume_equal(model_ota_guard_begin_update(), -EBUSY);

	zassert_equal(model_ota_guard_check_drained(), -EBUSY);
}

ZTEST(model_ota_guard, test_check_drained_after_reader_released)
{
	zassume_ok(model_ota_guard_acquire());
	zassume_equal(model_ota_guard_begin_update(), -EBUSY);
	model_ota_guard_release();

	zassert_ok(model_ota_guard_check_drained());
}

ZTEST(model_ota_guard, test_check_drained_when_ready)
{
	zassert_equal(model_ota_guard_check_drained(), -EINVAL);
}
