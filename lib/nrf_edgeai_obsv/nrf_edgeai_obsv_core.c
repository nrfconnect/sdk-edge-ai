/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */

#include <errno.h>
#include <stdbool.h>
#include <string.h>

#include <nrf_edgeai_obsv/nrf_edgeai_obsv_core.h>

#if defined(__ZEPHYR__)
#include <zephyr/sys/__assert.h>
#define OBSV_CORE_ASSERT(test, fmt, ...) __ASSERT(test, fmt, ##__VA_ARGS__)
#else
#include <assert.h>
#define OBSV_CORE_ASSERT(test, fmt, ...) assert(test)
#endif

int nrf_edgeai_obsv_core_init(nrf_edgeai_obsv_core_t *p_ctx,
			      const nrf_edgeai_obsv_model_info_t *p_model)
{
	if ((p_ctx == NULL) || (p_model == NULL)) {
		return -EINVAL;
	}

	if (p_model->num_classes == 0 ||
	    p_model->num_classes > CONFIG_NRF_EDGEAI_OBSV_MAX_CLASSES) {
		return -EINVAL;
	}

	memset(p_ctx, 0, sizeof(*p_ctx));
	p_ctx->model = *p_model;

	return 0;
}

int nrf_edgeai_obsv_core_reset(nrf_edgeai_obsv_core_t *p_ctx)
{
	if (p_ctx == NULL) {
		return -EINVAL;
	}

	p_ctx->num_inferences = 0;
	p_ctx->num_features = 0;

	nrf_edgeai_obsv_metric_t *p_metric = p_ctx->p_metrics_list;

	while (p_metric != NULL) {
		if (p_metric->clear != NULL) {
			p_metric->clear(p_metric->priv);
		}
		p_metric = p_metric->p_next;
	}

	return 0;
}

int nrf_edgeai_obsv_core_register(nrf_edgeai_obsv_core_t *p_ctx, nrf_edgeai_obsv_metric_t *p_metric,
				  const void *p_cfg)
{
	if ((p_ctx == NULL) || (p_metric == NULL)) {
		return -EINVAL;
	}

	if (p_metric->snapshot == NULL) {
		return -EINVAL;
	}

	if (p_ctx->num_metrics == UINT8_MAX) {
		return -ENOMEM;
	}

	nrf_edgeai_obsv_metric_t *p_tail = NULL;
	nrf_edgeai_obsv_metric_t *p = p_ctx->p_metrics_list;

	while (p != NULL) {
		if (p == p_metric) {
			return -EALREADY;
		}
		p_tail = p;
		p = p->p_next;
	}

	if (p_metric->init != NULL) {
		p_metric->init(p_cfg, p_metric->priv);
	}

	p_metric->p_next = NULL;

	if (p_tail == NULL) {
		p_ctx->p_metrics_list = p_metric;
	} else {
		p_tail->p_next = p_metric;
	}

	p_ctx->num_metrics++;

	return 0;
}

int nrf_edgeai_obsv_core_deregister(nrf_edgeai_obsv_core_t *p_ctx,
				    nrf_edgeai_obsv_metric_t *p_metric)
{
	if ((p_ctx == NULL) || (p_metric == NULL)) {
		return -EINVAL;
	}

	bool removed = false;

	if (p_ctx->p_metrics_list == p_metric) {
		p_ctx->p_metrics_list = p_metric->p_next;
		removed = true;
	} else if (p_ctx->p_metrics_list != NULL) {
		nrf_edgeai_obsv_metric_t *p_prev = p_ctx->p_metrics_list;

		while ((p_prev->p_next != NULL) && (p_prev->p_next != p_metric)) {
			p_prev = p_prev->p_next;
		}

		if (p_prev->p_next == p_metric) {
			p_prev->p_next = p_metric->p_next;
			removed = true;
		}
	}

	if (removed) {
		p_metric->p_next = NULL;
		p_ctx->num_metrics--;
	}

	return 0;
}

static void probs_info_compute(const float *p_probs, uint16_t n,
			       nrf_edgeai_obsv_probs_info_t *p_info)
{
	uint16_t cls = 0;
	float top1 = p_probs[0];
	float top2 = 0.0f;
	bool have_top2 = false;

	for (uint16_t i = 1; i < n; i++) {
		const float p = p_probs[i];

		if (p > top1) {
			top2 = top1;
			top1 = p;
			cls = i;
			have_top2 = true;
		} else if (!have_top2 || (p > top2)) {
			top2 = p;
			have_top2 = true;
		}
	}

	p_info->cls = cls;
	p_info->top1 = top1;
	p_info->top2 = top2;
}

static void dispatch_probs(nrf_edgeai_obsv_core_t *p_ctx, const float *p_probs, uint16_t n)
{
	nrf_edgeai_obsv_metric_t *p_metric = p_ctx->p_metrics_list;
	nrf_edgeai_obsv_probs_info_t info;
	bool have_info = false;

	while (p_metric != NULL) {
		if (p_metric->update_probs != NULL) {
			if (!have_info) {
				probs_info_compute(p_probs, n, &info);
				have_info = true;
			}
			p_metric->update_probs(p_probs, n, &info, p_metric->priv);
		}
		p_metric = p_metric->p_next;
	}
}

static void dispatch_features(nrf_edgeai_obsv_core_t *p_ctx, const float *p_feats, uint16_t n)
{
	nrf_edgeai_obsv_metric_t *p_metric = p_ctx->p_metrics_list;

	while (p_metric != NULL) {
		if (p_metric->update_features != NULL) {
			p_metric->update_features(p_feats, n, p_metric->priv);
		}
		p_metric = p_metric->p_next;
	}
}

int nrf_edgeai_obsv_core_update_probs(nrf_edgeai_obsv_core_t *p_ctx, const float *p_probs)
{
	if ((p_ctx == NULL) || (p_probs == NULL)) {
		return -EINVAL;
	}

	dispatch_probs(p_ctx, p_probs, p_ctx->model.num_classes);

	p_ctx->num_inferences++;

	return 0;
}

int nrf_edgeai_obsv_core_update_features(nrf_edgeai_obsv_core_t *p_ctx, const float *p_feats,
					 uint16_t n)
{
	if ((p_ctx == NULL) || (p_feats == NULL)) {
		return -EINVAL;
	}

	dispatch_features(p_ctx, p_feats, n);

	p_ctx->num_features++;

	return 0;
}

int nrf_edgeai_obsv_core_for_each_metric(nrf_edgeai_obsv_core_t *p_ctx,
					 nrf_edgeai_obsv_metric_cb_t cb, void *user)
{
	if ((p_ctx == NULL) || (cb == NULL)) {
		return -EINVAL;
	}

	nrf_edgeai_obsv_metric_t *p_metric = p_ctx->p_metrics_list;

	while (p_metric != NULL) {
		if (p_metric->finalize != NULL) {
			p_metric->finalize(p_metric->priv);
		}

		nrf_edgeai_obsv_metric_snapshot_t snap = {0};

		p_metric->snapshot(&snap, p_metric->priv);

		OBSV_CORE_ASSERT(((snap.counts_type == NRF_EDGEAI_OBSV_COUNTS_U32) &&
				  (snap.counts != NULL)) ||
					 ((snap.counts_type == NRF_EDGEAI_OBSV_COUNTS_U16) &&
					  (snap.counts16 != NULL)),
				 "metric %u: counts_type %d unset or its pointer is NULL",
				 (unsigned int)snap.metric_id, (int)snap.counts_type);

		if (!cb(&snap, user)) {
			break;
		}

		p_metric = p_metric->p_next;
	}

	return 0;
}
