/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#include <model_ota/model_ota_guard.h>

#include <errno.h>

#include <zephyr/kernel.h>
#include <zephyr/sys/clock.h>

#include "model_ota_guard_internal.h"

/* Protects update_active and readers. */
static K_MUTEX_DEFINE(guard_mutex);
static K_CONDVAR_DEFINE(readers_cv);
static bool update_active;
static uint32_t readers;

int model_ota_guard_acquire(void)
{
	int rc = 0;

	k_mutex_lock(&guard_mutex, K_FOREVER);

	if (update_active) {
		rc = -EBUSY;
	} else {
		readers++;
	}

	k_mutex_unlock(&guard_mutex);

	return rc;
}

void model_ota_guard_release(void)
{
	k_mutex_lock(&guard_mutex, K_FOREVER);

	__ASSERT(readers > 0U, "Model OTA guard released without an active reader");

	if (readers > 0U) {
		readers--;
	}

	k_condvar_broadcast(&readers_cv);
	k_mutex_unlock(&guard_mutex);
}

int model_ota_guard_begin_update(void)
{
	const k_timeout_t timeout = K_MSEC(CONFIG_MODEL_OTA_GUARD_DRAIN_TIMEOUT_MS);
	k_timepoint_t deadline = sys_timepoint_calc(timeout);
	int rc = 0;

	k_mutex_lock(&guard_mutex, K_FOREVER);

	if (update_active) {
		k_mutex_unlock(&guard_mutex);
		return -EALREADY;
	}

	update_active = true;

	while (readers > 0U) {
		k_timeout_t remaining = sys_timepoint_timeout(deadline);

		if (K_TIMEOUT_EQ(remaining, K_NO_WAIT) ||
		    k_condvar_wait(&readers_cv, &guard_mutex, remaining) != 0) {
			rc = -EBUSY;
			break;
		}
	}

	k_mutex_unlock(&guard_mutex);

	return rc;
}

int model_ota_guard_check_drained(void)
{
	int rc = 0;

	k_mutex_lock(&guard_mutex, K_FOREVER);

	if (!update_active) {
		rc = -EINVAL;
	} else if (readers > 0U) {
		rc = -EBUSY;
	}

	k_mutex_unlock(&guard_mutex);

	return rc;
}

void model_ota_guard_abort_update(void)
{
	k_mutex_lock(&guard_mutex, K_FOREVER);
	update_active = false;
	k_mutex_unlock(&guard_mutex);
}

#if defined(CONFIG_ZTEST)
void model_ota_guard_tests_reset(void)
{
	k_mutex_lock(&guard_mutex, K_FOREVER);
	readers = 0U;
	update_active = false;
	k_condvar_broadcast(&readers_cv);
	k_mutex_unlock(&guard_mutex);
}
#endif
