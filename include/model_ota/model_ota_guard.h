/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

/**
 * @addtogroup model_ota
 * @{
 */

#ifndef MODEL_OTA_MODEL_OTA_GUARD_H_
#define MODEL_OTA_MODEL_OTA_GUARD_H_

/**
 * @file
 * @brief Model access guard.
 *
 * A loaded model lives in its model partition, which a model update rewrites. Hold a reader
 * around any access to a loaded model, for example inference with
 * nrf_axon_nn_model_infer_sync(). For asynchronous inference, release the reader in the
 * completion callback.
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Acquire a model access reader.
 *
 * Release it with model_ota_guard_release().
 *
 * @retval 0 Model access is permitted.
 * @retval -EBUSY A model update started, so model access is blocked.
 */
int model_ota_guard_acquire(void);

/**
 * @brief Release a reader acquired with model_ota_guard_acquire().
 */
void model_ota_guard_release(void);

#ifdef __cplusplus
}
#endif

#endif /* MODEL_OTA_MODEL_OTA_GUARD_H_ */

/**
 * @}
 */
