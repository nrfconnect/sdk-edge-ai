/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#include <model_ota/model_ota_mcumgr.h>

#include <sys/errno.h>

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
#include <zephyr/mgmt/mcumgr/mgmt/callbacks.h>
#include <zephyr/mgmt/mcumgr/mgmt/handlers.h>
#include <zephyr/mgmt/mcumgr/grp/img_mgmt/img_mgmt.h>
#include <zephyr/mgmt/mcumgr/grp/img_mgmt/img_mgmt_callbacks.h>
#include <zephyr/mgmt/mcumgr/mgmt/mgmt_defines.h>
#include <zephyr/sys/atomic.h>

#include "model_ota_guard_internal.h"
#include "model_ota_guarded_image.h"

LOG_MODULE_DECLARE(model_ota, CONFIG_MODEL_OTA_LOG_LEVEL);

/*
 * The model access guard is device-wide and MCUmgr keeps a single upload session, so all guarded
 * images share one state machine under one lock, driven by img_mgmt events.
 */
enum upload_state {
	/* Guard not owned. */
	UPLOAD_IDLE = 0,
	/*
	 * Chunk 0 rejected with MGMT_ERR_EBUSY because readers did not drain in time. The guard
	 * stays blocked, so a retry only checks the drain. Nothing was written, so the guard is
	 * released if no retry arrives within CONFIG_MODEL_OTA_MCUMGR_DRAIN_RETRY_WINDOW_MS.
	 */
	UPLOAD_DRAIN_RETRY,
	/*
	 * Chunk 0 accepted, guard blocked and drained. Nothing is written before DFU_STARTED, so a
	 * DFU_STOPPED here releases the guard.
	 */
	UPLOAD_ARMED,
	/* A model partition is being written. Also while the upload is stalled. */
	UPLOAD_WRITING,
	/* A model upload ended after writing. The guard stays blocked until reset. */
	UPLOAD_LOCKED,
	/* Chunk 0 accepted in LOCKED. Nothing is written before DFU_STARTED. */
	UPLOAD_LOCKED_ARMED,
};

/* Delay before the drain_retry_window_expired work tries the busy lock again. */
#define DRAIN_RETRY_LOCK_RETRY_MS 10

static void drain_retry_window_expired(struct k_work *work);

static K_MUTEX_DEFINE(upload_lock);
static K_WORK_DELAYABLE_DEFINE(drain_retry_work, drain_retry_window_expired);

static enum upload_state state;

/* Guarded image of the model upload accepted at chunk 0, or NULL. */
static const struct model_ota_guarded_image *upload_image;
/* Flash area of the last model upload accepted at chunk 0. Checked by asserts only. */
static int upload_area_id = -1;

/* enum model_ota_mcumgr_status. Written under the lock, read without it. */
static atomic_t status = ATOMIC_INIT(MODEL_OTA_MCUMGR_STATUS_IDLE);
static model_ota_mcumgr_status_cb status_cb;

static const struct model_ota_guarded_image *find_guarded_image(uint32_t image_index)
{
	STRUCT_SECTION_FOREACH(model_ota_guarded_image, guarded) {
		if (guarded->image_index == image_index) {
			return guarded;
		}
	}

	return NULL;
}

static enum model_ota_mcumgr_status current_status(void)
{
	switch (state) {
	case UPLOAD_IDLE:
	case UPLOAD_ARMED:
		return MODEL_OTA_MCUMGR_STATUS_IDLE;

	case UPLOAD_DRAIN_RETRY:
		return MODEL_OTA_MCUMGR_STATUS_DEFERRED;

	case UPLOAD_WRITING:
		return MODEL_OTA_MCUMGR_STATUS_WRITING;

	case UPLOAD_LOCKED:
	case UPLOAD_LOCKED_ARMED:
		return MODEL_OTA_MCUMGR_STATUS_LOCKED;
	}

	CODE_UNREACHABLE;
}

static void update_status(void)
{
	const enum model_ota_mcumgr_status new_status = current_status();
	const enum model_ota_mcumgr_status old_status = atomic_set(&status, new_status);

	if (new_status != old_status && status_cb != NULL) {
		status_cb(new_status);
	}
}

static bool is_guard_held(void)
{
	return state != UPLOAD_IDLE && state != UPLOAD_DRAIN_RETRY;
}

static void release_guard(void)
{
	(void)k_work_cancel_delayable(&drain_retry_work);
	model_ota_guard_abort_update();
	upload_image = NULL;
	state = UPLOAD_IDLE;
}

static void lock_until_reset(const bool upload_completed)
{
	__ASSERT_NO_MSG(upload_image != NULL);

	if (upload_completed) {
		LOG_INF("%s model upload finished - reset the device to load the new model",
			upload_image->target_name);
	} else {
		LOG_WRN("%s model upload aborted", upload_image->target_name);
	}

	upload_image = NULL;
	state = UPLOAD_LOCKED;
}

static void defer_upload(const struct model_ota_guarded_image *guarded)
{
	upload_image = guarded;
	state = UPLOAD_DRAIN_RETRY;
	(void)k_work_reschedule(&drain_retry_work,
				K_MSEC(CONFIG_MODEL_OTA_MCUMGR_DRAIN_RETRY_WINDOW_MS));

	LOG_WRN("%s model upload deferred - model access was active", guarded->target_name);
}

static void drain_retry_window_expired(struct k_work *work)
{
	struct k_work_delayable *dwork = k_work_delayable_from_work(work);

	if (k_mutex_lock(&upload_lock, K_NO_WAIT) != 0) {
		/* Retry busy lock later. No effect if already scheduled by rejected retry. */
		(void)k_work_schedule(dwork, K_MSEC(DRAIN_RETRY_LOCK_RETRY_MS));

		return;
	}

	/* A rejected retry may have restarted the window while this work was queued. */
	const bool not_rescheduled =
		(k_work_delayable_busy_get(dwork) & (K_WORK_DELAYED | K_WORK_QUEUED)) == 0;

	if (state == UPLOAD_DRAIN_RETRY && not_rescheduled) {
		LOG_WRN("%s model upload not retried - model access resumed",
			upload_image->target_name);
		release_guard();
	}

	update_status();
	k_mutex_unlock(&upload_lock);
}

static enum mgmt_cb_return reserve_guard(const struct model_ota_guarded_image *guarded,
					 const int area_id, int32_t *rc)
{
	int err;

	switch (state) {
	case UPLOAD_IDLE:
		err = model_ota_guard_begin_update();

		if (err == -EALREADY) {
			/* Another model update owns the guard, so do not defer or release it. */
			LOG_WRN("%s model upload rejected - another model update is active",
				guarded->target_name);
			*rc = MGMT_ERR_EBUSY;

			return MGMT_CB_ERROR_RC;
		}

		if (err != 0) {
			defer_upload(guarded);
			*rc = MGMT_ERR_EBUSY;

			return MGMT_CB_ERROR_RC;
		}

		state = UPLOAD_ARMED;
		break;

	case UPLOAD_DRAIN_RETRY:
		if (model_ota_guard_check_drained() != 0) {
			defer_upload(guarded);
			*rc = MGMT_ERR_EBUSY;

			return MGMT_CB_ERROR_RC;
		}

		(void)k_work_cancel_delayable(&drain_retry_work);

		state = UPLOAD_ARMED;
		break;

	case UPLOAD_ARMED:
		/* Restarted upload. The guard is already blocked and drained. */
		break;

	case UPLOAD_WRITING:
		/* Restarted upload. A model partition was modified, so stay in WRITING. */
		if (guarded != upload_image) {
			LOG_WRN("%s model incomplete - upload replaced by %s model upload",
				upload_image->target_name, guarded->target_name);
		}

		break;

	case UPLOAD_LOCKED:
	case UPLOAD_LOCKED_ARMED:
		state = UPLOAD_LOCKED_ARMED;
		break;
	}

	upload_image = guarded;
	upload_area_id = area_id;

	return MGMT_CB_OK;
}

static void supersede_by_not_guarded_image(uint32_t image_index)
{
	/*
	 * An upload of another image replaces the single MCUmgr upload session. A deferred or
	 * armed model upload is dropped, and a writing one never finishes.
	 */
	switch (state) {
	case UPLOAD_IDLE:
	case UPLOAD_LOCKED:
		/* No model upload to supersede. */
		break;

	case UPLOAD_DRAIN_RETRY:
	case UPLOAD_ARMED:
		LOG_INF("Model upload dropped by an upload of image %u - model access resumed",
			image_index);
		release_guard();
		break;

	case UPLOAD_WRITING:
		lock_until_reset(false);
		break;

	case UPLOAD_LOCKED_ARMED:
		/* The model upload accepted at chunk 0 did not start writing. */
		upload_image = NULL;
		state = UPLOAD_LOCKED;
		break;
	}
}

static enum mgmt_cb_return handle_dfu_chunk(const struct img_mgmt_upload_check *upload_check,
					    int32_t *rc)
{
	const struct img_mgmt_upload_req *req = upload_check->req;
	const struct img_mgmt_upload_action *action = upload_check->action;
	const struct model_ota_guarded_image *guarded;

	__ASSERT_NO_MSG(req != NULL && action != NULL);

	if (req->off != 0U) {
		/*
		 * Clients may omit "image" on later chunks, so match the flash area instead.
		 * img_mgmt writes them to the area of the session opened by an accepted chunk 0,
		 * and the guard is released only when that session ends.
		 */
		__ASSERT(action->area_id != upload_area_id || is_guard_held(),
			 "Model upload chunk without the model access guard");

		return MGMT_CB_OK;
	}

	guarded = find_guarded_image(req->image);

	if (guarded == NULL) {
		supersede_by_not_guarded_image(req->image);

		return MGMT_CB_OK;
	}

	return reserve_guard(guarded, action->area_id, rc);
}

static void handle_dfu_started(void)
{
	switch (state) {
	case UPLOAD_IDLE:
	case UPLOAD_LOCKED:
		/* Upload of another image. */
		break;

	case UPLOAD_ARMED:
	case UPLOAD_LOCKED_ARMED:
		__ASSERT_NO_MSG(upload_image != NULL);

		LOG_INF("%s model upload started - model access blocked",
			upload_image->target_name);
		state = UPLOAD_WRITING;
		break;

	case UPLOAD_WRITING:
		/* Restarted model upload. */
		break;

	default:
		__ASSERT(false, "Unexpected upload state %d", state);
	}
}

static void handle_dfu_pending(void)
{
	switch (state) {
	case UPLOAD_IDLE:
	case UPLOAD_LOCKED:
		/* Upload of another image. */
		break;

	case UPLOAD_WRITING:
		lock_until_reset(true);
		break;

	default:
		__ASSERT(false, "Unexpected upload state %d", state);
	}
}

static void handle_dfu_stopped(void)
{
	switch (state) {
	case UPLOAD_IDLE:
		/* Upload of another image, or a model upload rejected for another model update. */
		break;

	case UPLOAD_DRAIN_RETRY:
		/* Follows our own MGMT_ERR_EBUSY. Keep the guard blocked for the retry. */
		break;

	case UPLOAD_ARMED:
		/* Stopped before writing, so the model is unchanged. */
		LOG_INF("%s model upload did not start - model access resumed",
			upload_image->target_name);
		release_guard();
		break;

	case UPLOAD_WRITING:
		lock_until_reset(false);
		break;

	case UPLOAD_LOCKED:
		/* Upload of another image. */
		break;

	case UPLOAD_LOCKED_ARMED:
		/* The model upload accepted at chunk 0 did not start writing. */
		upload_image = NULL;
		state = UPLOAD_LOCKED;
		break;
	}
}

static enum mgmt_cb_return img_mgmt_hook(uint32_t event, enum mgmt_cb_return prev_status,
					 int32_t *rc, uint16_t *group, bool *abort_more, void *data,
					 size_t data_size)
{
	enum mgmt_cb_return ret = MGMT_CB_OK;

	ARG_UNUSED(group);
	ARG_UNUSED(abort_more);

	/*
	 * A chunk rejected by an earlier hook is not written, and img_mgmt follows it with
	 * DFU_STOPPED. Skip it, so it does not wait for readers. Other events report what already
	 * happened, so handle them regardless of prev_status.
	 */
	if (event == MGMT_EVT_OP_IMG_MGMT_DFU_CHUNK && prev_status != MGMT_CB_OK) {
		return MGMT_CB_OK;
	}

	k_mutex_lock(&upload_lock, K_FOREVER);

	switch (event) {
	case MGMT_EVT_OP_IMG_MGMT_DFU_CHUNK:
		__ASSERT(data != NULL && data_size == sizeof(struct img_mgmt_upload_check),
			 "Malformed img_mgmt upload check event");
		ret = handle_dfu_chunk(data, rc);
		break;

	case MGMT_EVT_OP_IMG_MGMT_DFU_STARTED:
		handle_dfu_started();
		break;

	case MGMT_EVT_OP_IMG_MGMT_DFU_PENDING:
		handle_dfu_pending();
		break;

	case MGMT_EVT_OP_IMG_MGMT_DFU_STOPPED:
		handle_dfu_stopped();
		break;

	default:
		break;
	}

	update_status();
	k_mutex_unlock(&upload_lock);

	return ret;
}

static struct mgmt_callback img_mgmt_hook_cb = {
	.callback = img_mgmt_hook,
	.event_id = (MGMT_EVT_OP_IMG_MGMT_DFU_CHUNK | MGMT_EVT_OP_IMG_MGMT_DFU_STARTED |
		     MGMT_EVT_OP_IMG_MGMT_DFU_PENDING | MGMT_EVT_OP_IMG_MGMT_DFU_STOPPED),
};

static void model_ota_mcumgr_init(void)
{
	mgmt_callback_register(&img_mgmt_hook_cb);
}

/*
 * Registered at MCUmgr handler init. Hooks registered later, for example from main(), run after
 * this one. Hooks registered earlier must not set abort_more in mgmt_cb on image management
 * events.
 */
MCUMGR_HANDLER_DEFINE(model_ota_mcumgr, model_ota_mcumgr_init);

enum model_ota_mcumgr_status model_ota_mcumgr_status_get(void)
{
	return (enum model_ota_mcumgr_status)atomic_get(&status);
}

void model_ota_mcumgr_set_status_cb(model_ota_mcumgr_status_cb cb)
{
	k_mutex_lock(&upload_lock, K_FOREVER);
	status_cb = cb;
	k_mutex_unlock(&upload_lock);
}

#if defined(CONFIG_ZTEST)
void model_ota_mcumgr_tests_reset(void)
{
	k_mutex_lock(&upload_lock, K_FOREVER);
	(void)k_work_cancel_delayable(&drain_retry_work);
	upload_image = NULL;
	upload_area_id = -1;
	state = UPLOAD_IDLE;
	atomic_set(&status, MODEL_OTA_MCUMGR_STATUS_IDLE);
	status_cb = NULL;
	k_mutex_unlock(&upload_lock);
}
#endif
