/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#include <sys/errno.h>

#include <zephyr/fff.h>
#include <zephyr/kernel.h>
#include <zephyr/mgmt/mcumgr/mgmt/callbacks.h>
#include <zephyr/mgmt/mcumgr/mgmt/mgmt_defines.h>
#include <zephyr/mgmt/mcumgr/grp/img_mgmt/img_mgmt.h>
#include <zephyr/mgmt/mcumgr/grp/img_mgmt/img_mgmt_callbacks.h>
#include <zephyr/ztest.h>

#include <model_ota/model_ota_mcumgr.h>

#include "model_ota_guard_internal.h"

/*
 * MCUboot image indices of the model slots and of the application, from the overlay. The model
 * slot entries are in guarded_image_first.c and guarded_image_second.c.
 */
#define IMAGE_FIRST  1
#define IMAGE_SECOND 2
#define IMAGE_APP    0

/* Image index that img_mgmt decodes when a client omits "image" on a later chunk. */
#define IMAGE_OMITTED 0

/* Flash area that img_mgmt reports for an image. */
#define IMAGE_AREA(image) (100 + (image))

#define FIRST_CHUNK_OFFSET 0
#define LATER_CHUNK_OFFSET 64

#define RETRY_WINDOW_MS        CONFIG_MODEL_OTA_MCUMGR_DRAIN_RETRY_WINDOW_MS
#define RETRY_WINDOW_MARGIN_MS 50

DEFINE_FFF_GLOBALS;

FAKE_VALUE_FUNC(int, model_ota_guard_begin_update);
FAKE_VALUE_FUNC(int, model_ota_guard_check_drained);
FAKE_VOID_FUNC(model_ota_guard_abort_update);

FAKE_VOID_FUNC(status_notify, enum model_ota_mcumgr_status);

/*
 * Send an upload chunk check for the flash area @p area_id, as img_mgmt does, and return the
 * MCUmgr error code or 0.
 */
static int32_t send_chunk_to_area(uint32_t image, size_t off, int area_id)
{
	struct img_mgmt_upload_req req = {
		.image = image,
		.off = off,
	};
	struct img_mgmt_upload_action action = {
		.area_id = area_id,
	};
	struct img_mgmt_upload_check check = {
		.action = &action,
		.req = &req,
	};
	int32_t err_rc = MGMT_ERR_EOK;
	uint16_t err_group = 0;

	if (mgmt_callback_notify(MGMT_EVT_OP_IMG_MGMT_DFU_CHUNK, &check, sizeof(check), &err_rc,
				 &err_group) == MGMT_CB_OK) {
		return MGMT_ERR_EOK;
	}

	return err_rc;
}

static int32_t send_chunk(uint32_t image, size_t off)
{
	return send_chunk_to_area(image, off, IMAGE_AREA(image));
}

static void send_event(uint32_t event)
{
	int32_t err_rc = MGMT_ERR_EOK;
	uint16_t err_group = 0;

	(void)mgmt_callback_notify(event, NULL, 0, &err_rc, &err_group);
}

static void start_upload(uint32_t image)
{
	zassume_equal(send_chunk(image, FIRST_CHUNK_OFFSET), MGMT_ERR_EOK);
	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STARTED);
}

static void lock_upload(void)
{
	start_upload(IMAGE_FIRST);
	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_PENDING);
	zassume_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_LOCKED);
}

/* Reject chunk 0 for active model access, followed by DFU_STOPPED as img_mgmt sends it. */
static void defer_upload(uint32_t image)
{
	model_ota_guard_begin_update_fake.return_val = -EBUSY;
	zassume_equal(send_chunk(image, FIRST_CHUNK_OFFSET), MGMT_ERR_EBUSY);
	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STOPPED);
	zassume_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_DEFERRED);
}

static bool reject_chunks;

/* Upload check hook of another library, rejecting chunks when reject_chunks is set. */
static enum mgmt_cb_return reject_chunk_hook(uint32_t event, enum mgmt_cb_return prev_status,
					     int32_t *rc, uint16_t *group, bool *abort_more,
					     void *data, size_t data_size)
{
	ARG_UNUSED(event);
	ARG_UNUSED(prev_status);
	ARG_UNUSED(group);
	ARG_UNUSED(abort_more);
	ARG_UNUSED(data);
	ARG_UNUSED(data_size);

	if (!reject_chunks) {
		return MGMT_CB_OK;
	}

	*rc = MGMT_ERR_EACCESSDENIED;

	return MGMT_CB_ERROR_RC;
}

static struct mgmt_callback reject_chunk_cb = {
	.callback = reject_chunk_hook,
	.event_id = MGMT_EVT_OP_IMG_MGMT_DFU_CHUNK,
};

/* Registered before the MCUmgr handlers, so that it runs before the library hook. */
static int reject_chunk_hook_init(void)
{
	mgmt_callback_register(&reject_chunk_cb);

	return 0;
}

SYS_INIT(reject_chunk_hook_init, POST_KERNEL, 0);

static void before(void *fixture)
{
	ARG_UNUSED(fixture);

	model_ota_mcumgr_tests_reset();
	RESET_FAKE(model_ota_guard_begin_update);
	RESET_FAKE(model_ota_guard_check_drained);
	RESET_FAKE(model_ota_guard_abort_update);
	RESET_FAKE(status_notify);
	FFF_RESET_HISTORY();
	reject_chunks = false;
}

ZTEST_SUITE(model_ota_mcumgr_upload_check, NULL, NULL, before, NULL, NULL);

/** @brief Chunk 0 of a model image blocks model access. */
ZTEST(model_ota_mcumgr_upload_check, test_model_chunk_blocks_access)
{
	const int32_t rc = send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET);

	zassert_equal(rc, MGMT_ERR_EOK);
	zassert_equal(model_ota_guard_begin_update_fake.call_count, 1);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
}

/** @brief Each guarded image is recognized. */
ZTEST(model_ota_mcumgr_upload_check, test_second_model_chunk_blocks_access)
{
	const int32_t rc = send_chunk(IMAGE_SECOND, FIRST_CHUNK_OFFSET);

	zassert_equal(rc, MGMT_ERR_EOK);
	zassert_equal(model_ota_guard_begin_update_fake.call_count, 1);
}

/** @brief A full upload of a non-model image leaves model access and the status alone. */
ZTEST(model_ota_mcumgr_upload_check, test_other_image_ignored)
{
	int32_t rc_chunk_0, rc_later_chunk;

	model_ota_mcumgr_set_status_cb(status_notify);

	rc_chunk_0 = send_chunk(IMAGE_APP, FIRST_CHUNK_OFFSET);
	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STARTED);
	rc_later_chunk = send_chunk(IMAGE_APP, LATER_CHUNK_OFFSET);
	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_PENDING);

	zassert_equal(rc_chunk_0, MGMT_ERR_EOK);
	zassert_equal(rc_later_chunk, MGMT_ERR_EOK);
	zassert_equal(model_ota_guard_begin_update_fake.call_count, 0);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_IDLE);
	zassert_equal(status_notify_fake.call_count, 0);
}

/** @brief Later chunks of a started model upload are accepted. */
ZTEST(model_ota_mcumgr_upload_check, test_later_chunk_accepted)
{
	start_upload(IMAGE_FIRST);

	const int32_t rc = send_chunk(IMAGE_FIRST, LATER_CHUNK_OFFSET);

	zassert_equal(rc, MGMT_ERR_EOK);
}

/** @brief Later chunks without "image" continue the model upload. */
ZTEST(model_ota_mcumgr_upload_check, test_later_chunk_image_omitted_continues_upload)
{
	start_upload(IMAGE_FIRST);

	const int32_t rc =
		send_chunk_to_area(IMAGE_OMITTED, LATER_CHUNK_OFFSET, IMAGE_AREA(IMAGE_FIRST));

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_PENDING);

	zassert_equal(rc, MGMT_ERR_EOK);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_LOCKED);
}

/** @brief A model upload is rejected, not deferred, while another model update owns the guard. */
ZTEST(model_ota_mcumgr_upload_check, test_other_update_owner_rejects_upload)
{
	model_ota_guard_begin_update_fake.return_val = -EALREADY;

	const int32_t rc = send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STOPPED);

	zassert_equal(rc, MGMT_ERR_EBUSY);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_IDLE);
	/* The guard belongs to the other update. */
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
}

/** @brief A chunk rejected by an earlier hook neither takes the guard nor defers the upload. */
ZTEST(model_ota_mcumgr_upload_check, test_chunk_rejected_by_earlier_hook_ignored)
{
	reject_chunks = true;

	const int32_t rc = send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STOPPED);

	zassert_equal(rc, MGMT_ERR_EACCESSDENIED);
	zassert_equal(model_ota_guard_begin_update_fake.call_count, 0);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_IDLE);
}
ZTEST_SUITE(model_ota_mcumgr_deferral, NULL, NULL, before, NULL, NULL);

/** @brief Active model access defers the upload, also after img_mgmt reports it stopped. */
ZTEST(model_ota_mcumgr_deferral, test_active_access_defers_upload)
{
	model_ota_guard_begin_update_fake.return_val = -EBUSY;

	const int32_t rc = send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STOPPED);

	zassert_equal(rc, MGMT_ERR_EBUSY);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_DEFERRED);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
}

/** @brief A retry after model access ended is accepted without taking the guard again. */
ZTEST(model_ota_mcumgr_deferral, test_retry_after_drain_accepted)
{
	defer_upload(IMAGE_FIRST);

	const int32_t rc = send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET);

	zassert_equal(rc, MGMT_ERR_EOK);
	zassert_equal(model_ota_guard_check_drained_fake.call_count, 1);
	zassert_equal(model_ota_guard_begin_update_fake.call_count, 1);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_IDLE);
}

/** @brief A retry while model access is still active is rejected and stays deferred. */
ZTEST(model_ota_mcumgr_deferral, test_retry_while_active_rejected)
{
	defer_upload(IMAGE_FIRST);
	model_ota_guard_check_drained_fake.return_val = -EBUSY;

	const int32_t rc = send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET);

	zassert_equal(rc, MGMT_ERR_EBUSY);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_DEFERRED);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
}

/** @brief A retry rejected by an earlier hook keeps the deferred upload. */
ZTEST(model_ota_mcumgr_deferral, test_earlier_hook_reject_keeps_deferral)
{
	defer_upload(IMAGE_FIRST);
	reject_chunks = true;

	const int32_t rc = send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STOPPED);

	zassert_equal(rc, MGMT_ERR_EACCESSDENIED);
	zassert_equal(model_ota_guard_check_drained_fake.call_count, 0);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_DEFERRED);
}

/** @brief The guard is device-wide, so a retry may upload the other model image. */
ZTEST(model_ota_mcumgr_deferral, test_retry_of_other_model_accepted)
{
	defer_upload(IMAGE_FIRST);

	const int32_t rc = send_chunk(IMAGE_SECOND, FIRST_CHUNK_OFFSET);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STARTED);

	zassert_equal(rc, MGMT_ERR_EOK);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_WRITING);
}

/** @brief Model access resumes, and it is notified, when no retry arrives within the window. */
ZTEST(model_ota_mcumgr_deferral, test_window_expiry_resumes_access)
{
	model_ota_mcumgr_set_status_cb(status_notify);
	defer_upload(IMAGE_FIRST);

	k_msleep(RETRY_WINDOW_MS / 2);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);

	k_msleep(RETRY_WINDOW_MS / 2 + RETRY_WINDOW_MARGIN_MS);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 1);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_IDLE);
	zassert_equal(status_notify_fake.call_count, 2);
	zassert_equal(status_notify_fake.arg0_history[0], MODEL_OTA_MCUMGR_STATUS_DEFERRED);
	zassert_equal(status_notify_fake.arg0_history[1], MODEL_OTA_MCUMGR_STATUS_IDLE);
}

/** @brief A rejected retry restarts the window. */
ZTEST(model_ota_mcumgr_deferral, test_rejected_retry_restarts_window)
{
	defer_upload(IMAGE_FIRST);

	k_msleep(RETRY_WINDOW_MS / 2);
	model_ota_guard_check_drained_fake.return_val = -EBUSY;
	zassume_equal(send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET), MGMT_ERR_EBUSY);

	k_msleep(RETRY_WINDOW_MS / 2 + RETRY_WINDOW_MARGIN_MS);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);

	k_msleep(RETRY_WINDOW_MS / 2);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 1);
}

/** @brief An accepted retry stops the window, so model access stays blocked while writing. */
ZTEST(model_ota_mcumgr_deferral, test_accepted_retry_stops_window)
{
	defer_upload(IMAGE_FIRST);
	start_upload(IMAGE_FIRST);

	k_msleep(RETRY_WINDOW_MS + RETRY_WINDOW_MARGIN_MS);

	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_WRITING);
}

ZTEST_SUITE(model_ota_mcumgr_lifecycle, NULL, NULL, before, NULL, NULL);

/** @brief A model upload stopped before writing resumes model access without notification. */
ZTEST(model_ota_mcumgr_lifecycle, test_stop_before_start_resumes_access)
{
	model_ota_mcumgr_set_status_cb(status_notify);
	zassume_equal(send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET), MGMT_ERR_EOK);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STOPPED);

	zassert_equal(model_ota_guard_abort_update_fake.call_count, 1);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_IDLE);
	zassert_equal(status_notify_fake.call_count, 0);
}

/** @brief A finished model upload blocks model access until reset. */
ZTEST(model_ota_mcumgr_lifecycle, test_finished_upload_locked)
{
	start_upload(IMAGE_FIRST);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_PENDING);

	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_LOCKED);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
}

/** @brief A model upload stopped after it started writing blocks model access until reset. */
ZTEST(model_ota_mcumgr_lifecycle, test_aborted_upload_locked)
{
	start_upload(IMAGE_FIRST);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STOPPED);

	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_LOCKED);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
}

/** @brief A restart rejected by an earlier hook while writing locks after the stop. */
ZTEST(model_ota_mcumgr_lifecycle, test_earlier_hook_reject_while_writing_locks)
{
	start_upload(IMAGE_FIRST);
	reject_chunks = true;

	const int32_t rc = send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STOPPED);

	zassert_equal(rc, MGMT_ERR_EACCESSDENIED);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_LOCKED);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
}

/** @brief A model upload restarted while writing keeps writing, and a stop then locks. */
ZTEST(model_ota_mcumgr_lifecycle, test_restart_while_writing_keeps_writing)
{
	start_upload(IMAGE_FIRST);

	const int32_t rc = send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET);

	zassert_equal(rc, MGMT_ERR_EOK);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_WRITING);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STOPPED);

	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_LOCKED);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
}

/** @brief Switching to the other model image while writing keeps model access blocked. */
ZTEST(model_ota_mcumgr_lifecycle, test_switch_model_while_writing_keeps_writing)
{
	start_upload(IMAGE_FIRST);

	const int32_t rc = send_chunk(IMAGE_SECOND, FIRST_CHUNK_OFFSET);

	zassert_equal(rc, MGMT_ERR_EOK);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_WRITING);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_PENDING);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_LOCKED);
}

/** @brief Switching to the other model image before writing keeps the guard. */
ZTEST(model_ota_mcumgr_lifecycle, test_other_model_while_armed_accepted)
{
	zassume_equal(send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET), MGMT_ERR_EOK);

	const int32_t rc = send_chunk(IMAGE_SECOND, FIRST_CHUNK_OFFSET);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STARTED);

	zassert_equal(rc, MGMT_ERR_EOK);
	zassert_equal(model_ota_guard_begin_update_fake.call_count, 1);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_WRITING);
}

ZTEST_SUITE(model_ota_mcumgr_replacement, NULL, NULL, before, NULL, NULL);

/** @brief An upload of a non-model image drops a model upload accepted at chunk 0. */
ZTEST(model_ota_mcumgr_replacement, test_other_image_drops_armed_upload)
{
	zassume_equal(send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET), MGMT_ERR_EOK);

	zassume_equal(send_chunk(IMAGE_APP, FIRST_CHUNK_OFFSET), MGMT_ERR_EOK);

	zassert_equal(model_ota_guard_abort_update_fake.call_count, 1);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_IDLE);
}

/** @brief An upload of a non-model image drops a deferred model upload, and it is notified. */
ZTEST(model_ota_mcumgr_replacement, test_other_image_drops_deferred_upload)
{
	model_ota_mcumgr_set_status_cb(status_notify);
	defer_upload(IMAGE_FIRST);

	zassume_equal(send_chunk(IMAGE_APP, FIRST_CHUNK_OFFSET), MGMT_ERR_EOK);

	zassert_equal(model_ota_guard_abort_update_fake.call_count, 1);
	zassert_equal(status_notify_fake.call_count, 2);
	zassert_equal(status_notify_fake.arg0_val, MODEL_OTA_MCUMGR_STATUS_IDLE);
}

/** @brief An upload of a non-model image ends a model upload that started writing. */
ZTEST(model_ota_mcumgr_replacement, test_other_image_locks_writing_upload)
{
	start_upload(IMAGE_FIRST);

	zassume_equal(send_chunk(IMAGE_APP, FIRST_CHUNK_OFFSET), MGMT_ERR_EOK);

	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_LOCKED);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
}

/** @brief An upload of a non-model image drops a model upload accepted after the lock. */
ZTEST(model_ota_mcumgr_replacement, test_other_image_drops_upload_after_lock)
{
	lock_upload();
	zassume_equal(send_chunk(IMAGE_SECOND, FIRST_CHUNK_OFFSET), MGMT_ERR_EOK);

	start_upload(IMAGE_APP);

	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_LOCKED);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
}

/** @brief Uploads of a non-model image after the lock keep the lock. */
ZTEST(model_ota_mcumgr_replacement, test_other_image_after_lock_keeps_lock)
{
	lock_upload();

	start_upload(IMAGE_APP);
	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STOPPED);
	start_upload(IMAGE_APP);
	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_PENDING);

	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_LOCKED);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
}

ZTEST_SUITE(model_ota_mcumgr_after_lock, NULL, NULL, before, NULL, NULL);

/** @brief A model upload after the lock writes and locks again without taking the guard. */
ZTEST(model_ota_mcumgr_after_lock, test_upload_after_lock_writes)
{
	lock_upload();

	start_upload(IMAGE_FIRST);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_WRITING);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_PENDING);
	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_LOCKED);
	zassert_equal(model_ota_guard_begin_update_fake.call_count, 1);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
}

/** @brief A model upload after the lock that stops before writing keeps the lock. */
ZTEST(model_ota_mcumgr_after_lock, test_unstarted_upload_after_lock_keeps_lock)
{
	lock_upload();

	zassume_equal(send_chunk(IMAGE_SECOND, FIRST_CHUNK_OFFSET), MGMT_ERR_EOK);
	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STOPPED);

	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_LOCKED);
	zassert_equal(model_ota_guard_abort_update_fake.call_count, 0);
}

/** @brief DFU_STARTED without an accepted model chunk 0 after the lock does not write. */
ZTEST(model_ota_mcumgr_after_lock, test_start_without_model_chunk_after_lock_keeps_lock)
{
	lock_upload();

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STARTED);

	zassert_equal(model_ota_mcumgr_status_get(), MODEL_OTA_MCUMGR_STATUS_LOCKED);
}

ZTEST_SUITE(model_ota_mcumgr_notify, NULL, NULL, before, NULL, NULL);

/** @brief The callback is notified of each status change of a model upload. */
ZTEST(model_ota_mcumgr_notify, test_notify_writing_and_locked)
{
	model_ota_mcumgr_set_status_cb(status_notify);

	zassume_equal(send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET), MGMT_ERR_EOK);
	zassert_equal(status_notify_fake.call_count, 0);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STARTED);
	zassert_equal(status_notify_fake.call_count, 1);
	zassert_equal(status_notify_fake.arg0_val, MODEL_OTA_MCUMGR_STATUS_WRITING);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_PENDING);
	zassert_equal(status_notify_fake.call_count, 2);
	zassert_equal(status_notify_fake.arg0_val, MODEL_OTA_MCUMGR_STATUS_LOCKED);
}

/** @brief A model upload after the lock is notified only when it starts writing. */
ZTEST(model_ota_mcumgr_notify, test_notify_upload_after_lock)
{
	model_ota_mcumgr_set_status_cb(status_notify);
	lock_upload();

	zassume_equal(send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET), MGMT_ERR_EOK);
	zassert_equal(status_notify_fake.call_count, 2);

	send_event(MGMT_EVT_OP_IMG_MGMT_DFU_STARTED);
	zassert_equal(status_notify_fake.call_count, 3);
	zassert_equal(status_notify_fake.arg0_val, MODEL_OTA_MCUMGR_STATUS_WRITING);
}

/** @brief Leaving the deferral through an accepted retry is notified. */
ZTEST(model_ota_mcumgr_notify, test_notify_accepted_retry)
{
	model_ota_mcumgr_set_status_cb(status_notify);
	defer_upload(IMAGE_FIRST);

	zassume_equal(send_chunk(IMAGE_FIRST, FIRST_CHUNK_OFFSET), MGMT_ERR_EOK);

	zassert_equal(status_notify_fake.call_count, 2);
	zassert_equal(status_notify_fake.arg0_val, MODEL_OTA_MCUMGR_STATUS_IDLE);
}

/** @brief An unregistered callback is not notified. */
ZTEST(model_ota_mcumgr_notify, test_notify_unregistered)
{
	model_ota_mcumgr_set_status_cb(status_notify);
	model_ota_mcumgr_set_status_cb(NULL);

	lock_upload();

	zassert_equal(status_notify_fake.call_count, 0);
}
