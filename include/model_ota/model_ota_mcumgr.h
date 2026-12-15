/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

/**
 * @addtogroup model_ota
 * @{
 */

#ifndef MODEL_OTA_MODEL_OTA_MCUMGR_H_
#define MODEL_OTA_MODEL_OTA_MCUMGR_H_

/**
 * @file
 * @brief MCUmgr model upload status.
 *
 * The library blocks model access during MCUmgr model uploads by itself. This API only reports the
 * upload status.
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Status of MCUmgr model uploads.
 *
 * Model access is blocked in every status except @ref MODEL_OTA_MCUMGR_STATUS_IDLE.
 */
enum model_ota_mcumgr_status {
	/** No model upload is writing or awaiting a retry. */
	MODEL_OTA_MCUMGR_STATUS_IDLE = 0,

	/**
	 * A model upload was rejected because model access did not finish in time. No model
	 * partition was modified. Returns to @ref MODEL_OTA_MCUMGR_STATUS_IDLE if no retry arrives.
	 */
	MODEL_OTA_MCUMGR_STATUS_DEFERRED,

	/**
	 * A model partition is being written, and its contents are incomplete.
	 *
	 * @note If another img_mgmt request, such as an image erase, ends the upload session
	 * without an event, the status stays WRITING until the next model upload or a reset.
	 */
	MODEL_OTA_MCUMGR_STATUS_WRITING,

	/**
	 * A model upload ended, completed or aborted, after modifying a model partition. MCUboot
	 * validates the model images on reset. A new model upload that starts writing changes the
	 * status to @ref MODEL_OTA_MCUMGR_STATUS_WRITING.
	 */
	MODEL_OTA_MCUMGR_STATUS_LOCKED,
};

/**
 * @brief Get the status of MCUmgr model uploads.
 *
 * @note Does not block.
 *
 * @return Current status.
 */
enum model_ota_mcumgr_status model_ota_mcumgr_status_get(void);

/**
 * @brief Callback for MCUmgr model upload status changes.
 *
 * Called with the library lock held, from the MCUmgr thread and from the system workqueue. Must not
 * block.
 *
 * @param status New status.
 */
typedef void (*model_ota_mcumgr_status_cb)(enum model_ota_mcumgr_status status);

/**
 * @brief Set the status callback.
 *
 * @note Blocks until the library lock is free.
 *
 * @param cb Callback, or NULL to unregister.
 */
void model_ota_mcumgr_set_status_cb(model_ota_mcumgr_status_cb cb);

#if defined(CONFIG_ZTEST)
/* Return the upload state machine to idle, to isolate test cases. */
void model_ota_mcumgr_tests_reset(void);
#endif

#ifdef __cplusplus
}
#endif

#endif /* MODEL_OTA_MODEL_OTA_MCUMGR_H_ */

/**
 * @}
 */
