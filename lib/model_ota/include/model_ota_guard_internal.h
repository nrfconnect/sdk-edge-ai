/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#ifndef MODEL_OTA_MODEL_OTA_GUARD_INTERNAL_H_
#define MODEL_OTA_MODEL_OTA_GUARD_INTERNAL_H_

/* Model update side of the model access guard. */

/**
 * Block model access device-wide for a model update and wait for active readers.
 *
 * The guard has a single update owner: a model update that is already active must end with
 * model_ota_guard_abort_update() or a reset before another one can begin.
 *
 * @retval 0 Readers finished. Model access stays blocked.
 * @retval -EBUSY Readers did not finish in time. Model access stays blocked.
 * @retval -EALREADY A model update is already active. Nothing changed.
 */
int model_ota_guard_begin_update(void);

/**
 * Check again whether the readers of a guard blocked by model_ota_guard_begin_update() finished.
 *
 * @retval 0 Readers finished. Model access stays blocked.
 * @retval -EBUSY Readers are still active. Model access stays blocked.
 * @retval -EINVAL The guard is not blocked.
 */
int model_ota_guard_check_drained(void);

/** Permit model access again. Only safe when the model partition was not modified. */
void model_ota_guard_abort_update(void);

#if defined(CONFIG_ZTEST)
/** Drop all readers and permit model access again, to isolate test cases. */
void model_ota_guard_tests_reset(void);
#endif

#endif /* MODEL_OTA_MODEL_OTA_GUARD_INTERNAL_H_ */
