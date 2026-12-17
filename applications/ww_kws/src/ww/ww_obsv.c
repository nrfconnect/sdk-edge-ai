/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#include <zephyr/logging/log.h>
#include <zephyr/sys/util.h>

#include <nrf_edgeai_obsv/nrf_edgeai_obsv.h>
#include <nrf_edgeai_obsv/nrf_edgeai_obsv_memfault.h>
#include <nrf_edgeai_obsv/nrf_edgeai_obsv_metrics.h>

#include "../model_utils.h"
#include "ww_obsv.h"

LOG_MODULE_REGISTER(ww_obsv);

/* The model emits a single probability p. The probability metrics are defined over
 * a distribution: entropy normalizes by log(num_classes) and the top-2 margin needs
 * a runner-up, so a single-class vector makes them degenerate. The score is
 * therefore expanded into [1 - p, p] = [absent, present].
 */
#define WW_MODEL_OUTPUTS 1U
#define WW_OBSV_CLASSES	 2U

/* Mel feature vector length produced by the model DSP front end. */
#define WW_OBSV_FEATURES 40U

#define OBSV_WORDS(bytes) DIV_ROUND_UP(bytes, sizeof(uint32_t))

BUILD_ASSERT(CONFIG_NRF_EDGEAI_OBSV_MAX_CLASSES >= WW_OBSV_CLASSES,
	     "CONFIG_NRF_EDGEAI_OBSV_MAX_CLASSES is below the model class count");

static nrf_edgeai_obsv_ctx_t ctx;

/* One descriptor and one counter buffer per metric. Only tm and elch scale with
 * the class count; the other buffers are fixed by their row and bin counts.
 */
#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_TRANSITION_MATRIX)
static nrf_edgeai_obsv_metric_t tm;
static uint32_t tm_buf[OBSV_WORDS(NRF_EDGEAI_OBSV_TM_STORAGE_BYTES(WW_OBSV_CLASSES))];
#endif
#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_MODEL_CERTAINTY_DESC)
static nrf_edgeai_obsv_metric_t mcd;
static uint32_t mcd_buf[OBSV_WORDS(NRF_EDGEAI_OBSV_MCD_STORAGE_BYTES(WW_OBSV_CLASSES))];
#endif
#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_MEL_ENERGY_DESC)
static nrf_edgeai_obsv_metric_t med;
static uint32_t med_buf[OBSV_WORDS(NRF_EDGEAI_OBSV_MED_STORAGE_BYTES(WW_OBSV_FEATURES))];
BUILD_ASSERT(WW_OBSV_FEATURES <= CONFIG_NRF_EDGEAI_OBSV_MEL_ENERGY_DESC_MAX_FEATURES,
	     "CONFIG_NRF_EDGEAI_OBSV_MEL_ENERGY_DESC_MAX_FEATURES is below the feature count");
#endif
#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_MEL_SPECTRAL_DESC)
static nrf_edgeai_obsv_metric_t msd;
static uint32_t msd_buf[OBSV_WORDS(NRF_EDGEAI_OBSV_MSD_STORAGE_BYTES(WW_OBSV_FEATURES))];
#endif
#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_EPISODE_LC_HIST)
static nrf_edgeai_obsv_metric_t elch;
static uint32_t elch_buf[OBSV_WORDS(NRF_EDGEAI_OBSV_ELCH_STORAGE_BYTES(WW_OBSV_CLASSES))];
#endif

int ww_obsv_init(nrf_edgeai_t *model)
{
	nrf_edgeai_obsv_model_info_t info;
	int err;

	/* Read metadata with the real output count, then advertise the synthetic one. */
	err = obsv_model_info_from_model(model, WW_MODEL_OUTPUTS, &info);
	if (err) {
		LOG_ERR("Failed to get model info (err %d)", err);
		return err;
	}
	info.num_classes = WW_OBSV_CLASSES;

	err = nrf_edgeai_obsv_init(&ctx, &info);
	if (err) {
		LOG_ERR("Observability init failed (err %d)", err);
		return err;
	}

	/* Create each metric over its own buffer, then register it. The dump and CDR
	 * payload follow the registration order.
	 */
#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_TRANSITION_MATRIX)
	nrf_edgeai_obsv_metric_tm_create(&tm, tm_buf, WW_OBSV_CLASSES);
	err = nrf_edgeai_obsv_register(&ctx, &tm, NULL);
	if (err) {
		LOG_ERR("Failed to register tm metric (err %d)", err);
		return err;
	}
#endif
#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_MODEL_CERTAINTY_DESC)
	nrf_edgeai_obsv_metric_mcd_create(&mcd, mcd_buf, WW_OBSV_CLASSES);
	err = nrf_edgeai_obsv_register(&ctx, &mcd, NULL);
	if (err) {
		LOG_ERR("Failed to register mcd metric (err %d)", err);
		return err;
	}
#endif
#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_MEL_ENERGY_DESC)
	nrf_edgeai_obsv_metric_med_create(&med, med_buf, WW_OBSV_FEATURES);
	err = nrf_edgeai_obsv_register(&ctx, &med, NULL);
	if (err) {
		LOG_ERR("Failed to register med metric (err %d)", err);
		return err;
	}
#endif
#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_MEL_SPECTRAL_DESC)
	nrf_edgeai_obsv_metric_msd_create(&msd, msd_buf, WW_OBSV_FEATURES);
	err = nrf_edgeai_obsv_register(&ctx, &msd, NULL);
	if (err) {
		LOG_ERR("Failed to register msd metric (err %d)", err);
		return err;
	}
#endif
#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_EPISODE_LC_HIST)
	/* Linear length profile from Kconfig: no custom bounds table. */
	nrf_edgeai_obsv_metric_elch_create(&elch, elch_buf, WW_OBSV_CLASSES, NULL);
	err = nrf_edgeai_obsv_register(&ctx, &elch, NULL);
	if (err) {
		LOG_ERR("Failed to register elch metric (err %d)", err);
		return err;
	}
#endif

	err = nrf_edgeai_obsv_memfault_init(&ctx);
	if (err) {
		LOG_ERR("Memfault transport init failed (err %d)", err);
	}

	return err;
}

void ww_obsv_update_features(const float *feats, uint16_t n)
{
	if (n != WW_OBSV_FEATURES) {
		LOG_ERR("Invalid number of features (expected %d, got %d)", WW_OBSV_FEATURES, n);
		return;
	}

	int err = nrf_edgeai_obsv_update_features(&ctx, feats, n);

	if (err) {
		LOG_ERR("Failed to update features (err %d)", err);
	}
}

void ww_obsv_update_probs(float p)
{
	const float probs[WW_OBSV_CLASSES] = {1.0f - p, p};

	int err = nrf_edgeai_obsv_update_probs(&ctx, probs);

	if (err) {
		LOG_ERR("Failed to update probs (err %d)", err);
	}
}
