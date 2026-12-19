/*
 * Copyright (c) 2026 Nordic Semiconductor ASA
 *
 * SPDX-License-Identifier: LicenseRef-Nordic-5-Clause
 */
/**
 *
 * @defgroup nrf_edgeai_obsv_metrics Observability metrics
 * @{
 * @ingroup nrf_edgeai_obsv
 *
 * @brief Metric descriptors, storage macros, and snapshot types.
 *
 */
#ifndef NRF_EDGEAI_OBSV_METRICS_H
#define NRF_EDGEAI_OBSV_METRICS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Element type of a snapshot's counter matrix.
 *
 * Every metric sets it in snapshot(). With CONFIG_ASSERT the core asserts after each
 * snapshot() that the type is U32 or U16 and that its pointer is set; a consumer that meets a value
 * it does not know must not read the counters.
 */
enum nrf_edgeai_obsv_counts_type {
	/** @brief Invalid: snapshot() did not set the type. */
	NRF_EDGEAI_OBSV_COUNTS_NONE = 0,
	/** @brief @c uint32_t counters, in @c counts. */
	NRF_EDGEAI_OBSV_COUNTS_U32 = 1,
	/** @brief @c uint16_t counters, in @c counts16. */
	NRF_EDGEAI_OBSV_COUNTS_U16 = 2,
};

/**
 * @brief Read-only view over one metric's accumulated counters.
 *
 * Produced by nrf_edgeai_obsv_metric_t::snapshot() and consumed by transport
 * layers (e.g. the Memfault CDR glue) to encode counters into whatever wire
 * format the transport chooses. @p counts points directly into the metric's
 * @c priv storage and remains valid for the lifetime of the metric instance.
 *
 * Counters are a row-major 2-D matrix of @p num_rows x @p num_cols elements of
 * the type @p counts_type names; metrics with 1-D data set @p num_cols to 1. A
 * metric sets @p counts_type and the matching pointer of the union explicitly,
 * and a consumer reads @p counts_type before it reads the counters and rejects a
 * type it does not know.
 *
 * A metric may also report the configuration its counters were gathered with
 * (e.g. histogram ceilings) as a second row-major @c int32_t matrix of
 * @p config_rows x @p config_cols elements at @p config. The meaning and order
 * of the values is fixed per (@p metric_id, @p version). The core
 * zero-initializes the snapshot before calling snapshot(), so a metric with no
 * configuration leaves @p config NULL and nothing is emitted for it.
 *
 * Thread safety: snapshot() is not synchronized against concurrent
 * nrf_edgeai_obsv_core_update_probs() calls. Callers must ensure the update callbacks do not
 * overlap @c snapshot() (e.g. hold the context lock for the duration of
 * for_each_metric() or encode()).
 */
typedef struct {
	/** @brief On-wire metric identifier. */
	uint32_t metric_id;
	/** @brief Metric payload version. */
	uint32_t version;
	/** @brief Number of rows in the counter matrix. */
	uint16_t num_rows;
	/** @brief Number of columns in the counter matrix. */
	uint16_t num_cols;
	/** @brief Element type of the counter matrix; selects the member of the union below. */
	enum nrf_edgeai_obsv_counts_type counts_type;
	/**
	 * @brief Row-major counter matrix, @p num_rows x @p num_cols elements.
	 *
	 * Points into the metric's @c priv storage. Ownership remains with the
	 * metric; the transport must not free it. Read only the member that
	 * @p counts_type names.
	 */
	union {
		/** @brief Counters when @p counts_type is @ref NRF_EDGEAI_OBSV_COUNTS_U32. */
		const uint32_t *counts;
		/** @brief Counters when @p counts_type is @ref NRF_EDGEAI_OBSV_COUNTS_U16. */
		const uint16_t *counts16;
	};
	/** @brief Number of rows in the config matrix (0 = no configuration reported). */
	uint16_t config_rows;
	/** @brief Number of columns in the config matrix. */
	uint16_t config_cols;
	/**
	 * @brief Row-major config matrix, @p config_rows x @p config_cols int32s.
	 *
	 * NULL when the metric reports no configuration. Like @p counts it points
	 * into the metric's @c priv storage; ownership remains with the metric.
	 */
	const int32_t *config;
} nrf_edgeai_obsv_metric_snapshot_t;

/**
 * @brief Values derived from one class-probability vector, shared by all metrics.
 *
 * The core computes this once per @ref nrf_edgeai_obsv_update_probs call, in one
 * pass over the vector, and hands it to every metric that sets
 * @ref nrf_edgeai_obsv_metric_s::update_probs. It is computed only when at least
 * one registered metric uses it. The structure lives on the core's stack: the
 * pointer is valid only for the duration of the callback and must not be kept.
 */
typedef struct {
	/** @brief Dominant class: index of the largest probability, first of equal maxima. */
	uint16_t cls;
	/** @brief Largest probability, @c p_probs[cls]. */
	float top1;
	/** @brief Largest probability among the other classes; 0 with a single class. */
	float top2;
} nrf_edgeai_obsv_probs_info_t;

/**
 * @brief Observability metric operation table and list node.
 *
 * Each metric implementation provides an instance of this structure containing
 * callbacks, a @p priv pointer to its own storage, and a list link pointer.
 * Metrics are registered into the observability context as a singly linked list.
 *
 * An observability context carries two streams: the model output (the
 * class-probability vector, fed with @ref nrf_edgeai_obsv_update_probs) and,
 * optionally, the extracted input features fed to the model (fed with
 * @ref nrf_edgeai_obsv_update_features). A metric consumes a stream by setting
 * that stream's update callback: @ref nrf_edgeai_obsv_metric_s::update_probs or
 * @ref nrf_edgeai_obsv_metric_s::update_features. The core calls each callback
 * only for its own stream.
 *
 * Use @ref nrf_edgeai_obsv_metric_tm_create / @ref nrf_edgeai_obsv_metric_cpd_create
 * to initialize a metric descriptor with caller-provided storage.
 */
typedef struct nrf_edgeai_obsv_metric_s {
	/**
	 * @brief Initializes metric internal state.
	 * @param p_cfg Pointer to implementation-specific configuration.
	 * @param priv  Opaque per-instance storage pointer set by the define macro.
	 */
	void (*init)(const void *p_cfg, void *priv);

	/**
	 * @brief Consumes one class-probability vector together with its derived values.
	 *
	 * Called on every @ref nrf_edgeai_obsv_update_probs. The derived values in
	 * @p p_info are computed once per inference and shared by all metrics, so a
	 * metric that needs the dominant class or the top-2 probabilities does not
	 * scan the vector for them again. NULL if the metric does not consume the
	 * probability stream.
	 *
	 * @param p_probs Class probabilities of one inference.
	 * @param n       Number of entries in @p p_probs (@c num_classes).
	 * @param p_info  Values derived from @p p_probs. Valid only during the call.
	 * @param priv    Opaque per-instance storage pointer.
	 */
	void (*update_probs)(const float *p_probs, uint16_t n,
			     const nrf_edgeai_obsv_probs_info_t *p_info, void *priv);

	/**
	 * @brief Consumes one extracted input-feature vector.
	 *
	 * Called on every @ref nrf_edgeai_obsv_update_features. NULL if the metric
	 * does not consume the feature stream. A metric may set both update
	 * callbacks; the two streams are fed by separate calls, in the order the
	 * application makes them.
	 *
	 * @param p_feats Extracted features fed to the model for one inference.
	 * @param n       Number of entries in @p p_feats, as passed to
	 *                @ref nrf_edgeai_obsv_update_features.
	 * @param priv    Opaque per-instance storage pointer.
	 */
	void (*update_features)(const float *p_feats, uint16_t n, void *priv);

	/**
	 * @brief Resets accumulated counters without touching configuration.
	 *
	 * Called by nrf_edgeai_obsv_reset() to zero counters while preserving
	 * any configuration set at registration time (e.g. the custom bin edges
	 * of the probability distribution metric).
	 * If NULL, the reset is a no-op for this metric (counters are not cleared).
	 *
	 * @param priv Opaque per-instance storage pointer.
	 */
	void (*clear)(void *priv);

	/**
	 * @brief Finalizes metric state before a snapshot is taken.
	 *
	 * May be NULL if the metric does not compute derived values.
	 *
	 * @param priv Opaque per-instance storage pointer.
	 */
	void (*finalize)(void *priv);

	/**
	 * @brief Populates a read-only view over the metric's counters.
	 *
	 * Implementations set every field of @p out, including @p out->counts_type,
	 * and point the matching counter pointer (@p out->counts or
	 * @p out->counts16) directly at the live counter array inside @p priv. The pointer
	 * remains valid as long as @p priv is live (i.e. the metric instance
	 * exists). Callers must ensure no update callback runs concurrently while
	 * the snapshot is being read (e.g. hold the context lock for the
	 * duration of for_each_metric() or encode()).
	 *
	 * @param out  Output snapshot to populate.
	 * @param priv Opaque per-instance storage pointer.
	 */
	void (*snapshot)(nrf_edgeai_obsv_metric_snapshot_t *out, void *priv);

	/** @brief Opaque per-instance storage; set by the define macro. */
	void *priv;

	/** @brief Pointer to next metric in context list. */
	struct nrf_edgeai_obsv_metric_s *p_next;
} nrf_edgeai_obsv_metric_t;

/**
 * @brief Metric identifier values emitted by each metric's snapshot.
 */
enum nrf_edgeai_obsv_metric_id {
	NRF_EDGEAI_OBSV_METRIC_ID_MODEL_CERTAINTY_DESC = 1,
	NRF_EDGEAI_OBSV_METRIC_ID_CLASS_PRED_DIST = 2,
	NRF_EDGEAI_OBSV_METRIC_ID_TRANSITION_MATRIX = 3,
	NRF_EDGEAI_OBSV_METRIC_ID_MEL_ENERGY_DESC = 4,
	NRF_EDGEAI_OBSV_METRIC_ID_MEL_SPECTRAL_DESC = 5,
	NRF_EDGEAI_OBSV_METRIC_ID_EPISODE_LC_HIST = 6,
	NRF_EDGEAI_OBSV_METRIC_ID_FEATURES_RANGE_HEALTH = 9,
};

#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_TRANSITION_MATRIX)

/**
 * @brief Header (dimension fields) for the transition matrix metric storage.
 *
 * Shared between the storage macro and the metric implementation.
 * sizeof(_nrf_obsv_tm_hdr_t) == 4, which keeps the uint32_t matrix that
 * immediately follows naturally aligned.
 *
 * Not intended for direct use outside of the metric implementation.
 */
typedef struct {
	uint16_t num_classes;
	uint16_t prev;
} _nrf_obsv_tm_hdr_t;

_Static_assert(sizeof(_nrf_obsv_tm_hdr_t) == 4,
	       "Layout changed; update NRF_EDGEAI_OBSV_TM_STORAGE_BYTES and storage accessors");

/**
 * @brief Minimum byte size of a transition matrix storage buffer for @p n_classes classes.
 *
 * Use with @ref nrf_edgeai_obsv_metric_tm_create to size a caller-supplied buffer.
 * The buffer must be aligned to at least @c sizeof(uint32_t) bytes.
 */
#define NRF_EDGEAI_OBSV_TM_STORAGE_BYTES(n_classes)                                                \
	(sizeof(_nrf_obsv_tm_hdr_t) + (size_t)(n_classes) * (size_t)(n_classes) * sizeof(uint32_t))

/**
 * @brief Initialize a transition matrix metric using caller-provided storage.
 *
 * The caller allocates a buffer of at least @ref NRF_EDGEAI_OBSV_TM_STORAGE_BYTES
 * bytes, passes it here, then registers the metric with nrf_edgeai_obsv_core_register().
 *
 * @param metric    Metric descriptor to fill. Must not be NULL.
 * @param buf       Buffer of at least NRF_EDGEAI_OBSV_TM_STORAGE_BYTES(n_classes)
 *                  bytes, aligned to at least @c sizeof(uint32_t). Must not be NULL.
 * @param n_classes Number of model output classes (> 0).
 */
void nrf_edgeai_obsv_metric_tm_create(nrf_edgeai_obsv_metric_t *metric, void *buf,
				      uint16_t n_classes);

#endif /* CONFIG_NRF_EDGEAI_OBSV_METRIC_TRANSITION_MATRIX */

#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_MODEL_CERTAINTY_DESC)

/**
 * @brief Header (dimension/state fields) for the model certainty descriptor storage.
 *
 * Shared between the storage macro and the metric implementation so the layout
 * is defined in exactly one place. sizeof(_nrf_obsv_mcd_hdr_t) == 8, which keeps
 * the uint32_t counter array that immediately follows naturally aligned.
 * @c prev carries the previous inference's dominant class across updates (the
 * switching-rate state), sentinel 0xFFFF when no inference has been seen.
 *
 * Not intended for direct use outside of the metric implementation.
 */
typedef struct {
	uint16_t num_classes;
	uint16_t prev;
	uint8_t bin_num;
	uint8_t _pad[3];
} _nrf_obsv_mcd_hdr_t;

_Static_assert(sizeof(_nrf_obsv_mcd_hdr_t) == 8,
	       "Layout changed; update NRF_EDGEAI_OBSV_MCD_STORAGE_BYTES and storage accessors");

/** @brief Rows of the model certainty descriptor matrix. */
#define NRF_EDGEAI_OBSV_MCD_NUM_ROWS 3

/**
 * @brief Minimum byte size of a model certainty descriptor storage buffer.
 *
 * The descriptor is a fixed @ref NRF_EDGEAI_OBSV_MCD_NUM_ROWS x bin_num matrix
 * (entropy histogram, top-2 margin histogram, stability counters), so storage
 * does not depend on @p n_classes; the parameter is accepted only for symmetry
 * with the other metric storage macros. Use with
 * @ref nrf_edgeai_obsv_metric_mcd_create. The buffer must be aligned to at least
 * @c sizeof(uint32_t) bytes.
 */
#define NRF_EDGEAI_OBSV_MCD_STORAGE_BYTES(n_classes)                                               \
	(sizeof(_nrf_obsv_mcd_hdr_t) +                                                             \
	 (size_t)NRF_EDGEAI_OBSV_MCD_NUM_ROWS *                                                    \
		 CONFIG_NRF_EDGEAI_OBSV_MODEL_CERTAINTY_DESC_BIN_NUM * sizeof(uint32_t))

/**
 * @brief Initialize a model certainty descriptor metric using caller-provided storage.
 *
 * Consumes the class-probability stream (@ref nrf_edgeai_obsv_update_probs). Per
 * inference it derives, in one pass, prediction uncertainty, decisiveness and
 * temporal stability, accumulating them into a @c 3 x bin_num matrix:
 *   - row 0: histogram of the normalized Shannon entropy @c H(p)/ln(N) over
 *     [0, 1] (uncertainty; high = uncertain / out-of-distribution);
 *   - row 1: histogram of the top-2 margin @c p_top1-p_top2 over [0, 1]
 *     (decisiveness; low = ambiguous near-tie);
 *   - row 2: stability counters
 *     @c [switches, comparisons, majority_frames, confident_switches], the rest
 *     of the row zero-padded. @c switches / @c comparisons is the off-device
 *     switching rate; @c majority_frames counts inferences with @c p_top1 > 0.5;
 *     @c confident_switches counts switches into a @c p_top1 > 0.5 winner.
 *
 * One bin count (@c CONFIG_NRF_EDGEAI_OBSV_MODEL_CERTAINTY_DESC_BIN_NUM) is shared
 * by the entropy and margin histograms and sizes the stability-counter row.
 *
 * The caller allocates a buffer of at least @ref NRF_EDGEAI_OBSV_MCD_STORAGE_BYTES
 * bytes, passes it here, then registers the metric with nrf_edgeai_obsv_core_register().
 *
 * @param metric    Metric descriptor to fill. Must not be NULL.
 * @param buf       Buffer of at least NRF_EDGEAI_OBSV_MCD_STORAGE_BYTES(n_classes)
 *                  bytes, aligned to at least @c sizeof(uint32_t). Must not be NULL.
 * @param n_classes Number of model output classes (> 0).
 */
void nrf_edgeai_obsv_metric_mcd_create(nrf_edgeai_obsv_metric_t *metric, void *buf,
				       uint16_t n_classes);

#endif /* CONFIG_NRF_EDGEAI_OBSV_METRIC_MODEL_CERTAINTY_DESC */

#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_MEL_ENERGY_DESC)

/** @brief Layout of the config row reported by the mel energy descriptor. */
enum nrf_edgeai_obsv_med_config {
	/** @brief Lower scaling percentile p01, thousandths of a feature unit. */
	NRF_EDGEAI_OBSV_MED_CFG_SCALE_P01_MILLI = 0,
	/** @brief Upper scaling percentile p99, thousandths of a feature unit. */
	NRF_EDGEAI_OBSV_MED_CFG_SCALE_P99_MILLI = 1,
	/** @brief Number of config values (columns of the single config row). */
	NRF_EDGEAI_OBSV_MED_CFG_COUNT,
};

/**
 * @brief Header (dimension/scale fields) for the mel energy descriptor storage.
 *
 * Shared between the storage macro and the metric implementation.
 * sizeof(_nrf_obsv_med_hdr_t) == 12, which keeps the uint32_t counter array that
 * follows naturally aligned. @c cfg holds the configured percentile bounds
 * (p01 / p99, indexed by @ref nrf_edgeai_obsv_med_config) used to normalize
 * feature values into [0, 1]. They are thousandths of a feature unit, signed
 * (feature values, and so the percentiles, can be negative), so the snapshot
 * can point at them directly.
 *
 * Not intended for direct use outside of the metric implementation.
 */
typedef struct {
	int32_t cfg[NRF_EDGEAI_OBSV_MED_CFG_COUNT];
	uint16_t num_features;
	uint8_t bin_num;
	uint8_t _pad[1];
} _nrf_obsv_med_hdr_t;

_Static_assert(sizeof(_nrf_obsv_med_hdr_t) == 12,
	       "Layout changed; update NRF_EDGEAI_OBSV_MED_STORAGE_BYTES and storage accessors");

/** @brief Descriptor rows: mean energy, max energy, dynamic range, floor ratio. */
#define NRF_EDGEAI_OBSV_MED_NUM_ROWS 4

/**
 * @brief Minimum byte size of a mel energy descriptor storage buffer.
 *
 * The descriptor is @ref NRF_EDGEAI_OBSV_MED_NUM_ROWS rows of
 * @c CONFIG_NRF_EDGEAI_OBSV_MEL_ENERGY_DESC_BIN_NUM bins; storage does not depend
 * on @p n_features (accepted only for symmetry with the other metric storage
 * macros). Use with @ref nrf_edgeai_obsv_metric_med_create. The buffer must be
 * aligned to at least @c sizeof(uint32_t) bytes.
 */
#define NRF_EDGEAI_OBSV_MED_STORAGE_BYTES(n_features)                                              \
	(sizeof(_nrf_obsv_med_hdr_t) + (size_t)NRF_EDGEAI_OBSV_MED_NUM_ROWS *                      \
					       CONFIG_NRF_EDGEAI_OBSV_MEL_ENERGY_DESC_BIN_NUM *    \
					       sizeof(uint32_t))

/**
 * @brief Initialize a mel energy descriptor metric using caller-provided storage.
 *
 * Consumes the input-feature stream (@ref nrf_edgeai_obsv_update_features). Each
 * feature value is normalized into [0, 1] against the configured percentile
 * range [p01, p99] (@c CONFIG_NRF_EDGEAI_OBSV_MEL_ENERGY_DESC_SCALE_P01_MILLI /
 * @c _SCALE_P99_MILLI, in thousandths of a feature unit). The metric then derives
 * four per-frame statistics from the normalized vector — mean energy, max energy,
 * dynamic range (q95 - q05) — plus the floor-bin ratio (fraction of raw bins
 * <= 0) — and accumulates each into its own [0, 1] histogram row.
 *
 * The caller allocates a buffer of at least @ref NRF_EDGEAI_OBSV_MED_STORAGE_BYTES
 * bytes, passes it here, then registers the metric with nrf_edgeai_obsv_core_register().
 *
 * @param metric     Metric descriptor to fill. Must not be NULL.
 * @param buf        Buffer of at least NRF_EDGEAI_OBSV_MED_STORAGE_BYTES(n_features)
 *                   bytes, aligned to at least @c sizeof(uint32_t). Must not be NULL.
 * @param n_features Mel feature vector length (> 0), used to validate updates.
 */
void nrf_edgeai_obsv_metric_med_create(nrf_edgeai_obsv_metric_t *metric, void *buf,
				       uint16_t n_features);

#endif /* CONFIG_NRF_EDGEAI_OBSV_METRIC_MEL_ENERGY_DESC */

#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_MEL_SPECTRAL_DESC)

/**
 * @brief Header (dimension fields) for the mel spectral descriptor storage.
 *
 * Shared between the storage macro and the metric implementation.
 * sizeof(_nrf_obsv_msd_hdr_t) == 4, which keeps the uint32_t counter array that
 * follows naturally aligned. The metric stores no scale state: every row is a
 * scale-invariant shape statistic already in [0, 1].
 *
 * Not intended for direct use outside of the metric implementation.
 */
typedef struct {
	uint16_t num_features;
	uint8_t bin_num;
	uint8_t _pad[1];
} _nrf_obsv_msd_hdr_t;

_Static_assert(sizeof(_nrf_obsv_msd_hdr_t) == 4,
	       "Layout changed; update NRF_EDGEAI_OBSV_MSD_STORAGE_BYTES and storage accessors");

/** @brief Descriptor rows: low/mid/high ratio, centroid, spread, entropy, flatness, contrast. */
#define NRF_EDGEAI_OBSV_MSD_NUM_ROWS 8

/**
 * @brief Minimum byte size of a mel spectral descriptor storage buffer.
 *
 * The descriptor is @ref NRF_EDGEAI_OBSV_MSD_NUM_ROWS rows of
 * @c CONFIG_NRF_EDGEAI_OBSV_MEL_SPECTRAL_DESC_BIN_NUM bins; storage does not
 * depend on @p n_features (accepted only for symmetry with the other metric
 * storage macros). Use with @ref nrf_edgeai_obsv_metric_msd_create. The buffer
 * must be aligned to at least @c sizeof(uint32_t) bytes.
 */
#define NRF_EDGEAI_OBSV_MSD_STORAGE_BYTES(n_features)                                              \
	(sizeof(_nrf_obsv_msd_hdr_t) + (size_t)NRF_EDGEAI_OBSV_MSD_NUM_ROWS *                      \
					       CONFIG_NRF_EDGEAI_OBSV_MEL_SPECTRAL_DESC_BIN_NUM *  \
					       sizeof(uint32_t))

/**
 * @brief Initialize a mel spectral descriptor metric using caller-provided storage.
 *
 * Consumes the input-feature stream (@ref nrf_edgeai_obsv_update_features). For
 * each feature vector it derives eight scale-invariant spectral-shape statistics
 * — low/mid/high band energy ratios, spectral centroid, spread, entropy,
 * flatness, and contrast — each normalized to [0, 1] and accumulated into its own
 * histogram row. No amplitude calibration is required.
 *
 * The caller allocates a buffer of at least @ref NRF_EDGEAI_OBSV_MSD_STORAGE_BYTES
 * bytes, passes it here, then registers the metric with nrf_edgeai_obsv_core_register().
 *
 * @param metric     Metric descriptor to fill. Must not be NULL.
 * @param buf        Buffer of at least NRF_EDGEAI_OBSV_MSD_STORAGE_BYTES(n_features)
 *                   bytes, aligned to at least @c sizeof(uint32_t). Must not be NULL.
 * @param n_features Mel feature vector length (> 0), used to validate updates.
 */
void nrf_edgeai_obsv_metric_msd_create(nrf_edgeai_obsv_metric_t *metric, void *buf,
				       uint16_t n_features);

#endif /* CONFIG_NRF_EDGEAI_OBSV_METRIC_MEL_SPECTRAL_DESC */

#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_CLASS_PRED_DIST)

/** @brief Layout of the config row reported by the class predictions distribution. */
enum nrf_edgeai_obsv_cpd_config {
	/** @brief Streak length saturating the top streak bin (STREAK_TOP_BIN). */
	NRF_EDGEAI_OBSV_CPD_CFG_STREAK_TOP = 0,
	/** @brief Flicker tolerance, in bridged frames (STREAK_TOL). */
	NRF_EDGEAI_OBSV_CPD_CFG_STREAK_TOL = 1,
	/** @brief Number of config values (columns of the single config row). */
	NRF_EDGEAI_OBSV_CPD_CFG_COUNT,
};

/**
 * @brief Header (dimension/config/state fields) for the class predictions distribution storage.
 *
 * Shared between the storage macro and the metric implementation so the layout
 * is defined in exactly one place. sizeof(_nrf_obsv_cpd_hdr_t) == 20, which keeps
 * the uint32_t counter array that immediately follows naturally aligned.
 * @c cfg holds the streak binning ceiling and flicker tolerance (indexed by
 * @ref nrf_edgeai_obsv_cpd_config) as @c int32_t so the snapshot can point at it
 * directly; the @c cur_* fields carry the in-progress streak state across updates
 * (a streak is recorded only when it ends). The @c alt_* fields track the trailing
 * run of one mismatching class inside the tolerance window, so that if tolerance is
 * exhausted those frames count toward the new streak instead of being lost.
 *
 * Not intended for direct use outside of the metric implementation.
 */
typedef struct {
	int32_t cfg[NRF_EDGEAI_OBSV_CPD_CFG_COUNT];
	uint16_t num_classes;
	uint16_t cur_class;
	uint16_t alt_class;
	uint8_t bin_num;
	uint8_t cur_len;
	uint8_t cur_miss;
	uint8_t alt_len;
	uint8_t _pad[2];
} _nrf_obsv_cpd_hdr_t;

_Static_assert(sizeof(_nrf_obsv_cpd_hdr_t) == 20,
	       "Layout changed; update NRF_EDGEAI_OBSV_CPD_STORAGE_BYTES and storage accessors");

/** @brief Row-group count: the matrix is 2 x num_classes rows (probs, then streak). */
#define NRF_EDGEAI_OBSV_CPD_ROW_GROUPS 2

/**
 * @brief Minimum byte size of a class predictions distribution storage buffer for @p n_classes
 * classes.
 *
 * The matrix is @c 2*n_classes x bin_num (rows [0, n_classes) probability
 * distribution, rows [n_classes, 2*n_classes) streak distribution). Use with
 * @ref nrf_edgeai_obsv_metric_cpd_create to size a caller-supplied buffer. The
 * buffer must be aligned to at least @c sizeof(uint32_t) bytes.
 */
#define NRF_EDGEAI_OBSV_CPD_STORAGE_BYTES(n_classes)                                               \
	(sizeof(_nrf_obsv_cpd_hdr_t) + (size_t)NRF_EDGEAI_OBSV_CPD_ROW_GROUPS * (n_classes) *      \
					       CONFIG_NRF_EDGEAI_OBSV_CLASS_PRED_DIST_BIN_NUM *    \
					       sizeof(uint32_t))

/**
 * @brief Initialize a class predictions distribution metric using caller-provided storage.
 *
 * Consumes the class-probability stream (@ref nrf_edgeai_obsv_update_probs) and, per
 * inference, feeds two per-class views into one @c 2*num_classes x bin_num matrix:
 *   - rows @c [0, num_classes): the probability distribution — each class's
 *     predicted probability binned uniformly over [0, 1]; every inference adds one
 *     sample to every class row, so each of these rows sums to the inference count;
 *   - rows @c [num_classes, 2*num_classes): the streak distribution — a per-class
 *     histogram of how many consecutive inferences the dominant class (argmax)
 *     stays that class. A streak is recorded when it ends; up to
 *     @c CONFIG_NRF_EDGEAI_OBSV_CLASS_PRED_DIST_STREAK_TOL consecutive mismatching
 *     frames are bridged (not counted into the length, unless they turn out to
 *     start a new streak of another class, in which case they count toward that
 *     new streak). Streak lengths are
 *     binned uniformly over [1, TOP], lengths >= TOP saturating the top bin
 *     (@c CONFIG_NRF_EDGEAI_OBSV_CLASS_PRED_DIST_STREAK_TOP_BIN). These rows do not sum to the
 *     inference count.
 *
 * One bin count (@c CONFIG_NRF_EDGEAI_OBSV_CLASS_PRED_DIST_BIN_NUM) is shared by
 * both row groups. Merges the former probability distribution and class streak
 * distribution metrics.
 *
 * The caller allocates a buffer of at least @ref NRF_EDGEAI_OBSV_CPD_STORAGE_BYTES
 * bytes, passes it here, then registers the metric with nrf_edgeai_obsv_core_register().
 *
 * @param metric    Metric descriptor to fill. Must not be NULL.
 * @param buf       Buffer of at least NRF_EDGEAI_OBSV_CPD_STORAGE_BYTES(n_classes)
 *                  bytes, aligned to at least @c sizeof(uint32_t). Must not be NULL.
 * @param n_classes Number of model output classes (> 0).
 */
void nrf_edgeai_obsv_metric_cpd_create(nrf_edgeai_obsv_metric_t *metric, void *buf,
				       uint16_t n_classes);

#endif /* CONFIG_NRF_EDGEAI_OBSV_METRIC_CLASS_PRED_DIST */

#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_FEATURES_RANGE_HEALTH)

/**
 * @brief Header (dimension fields) for the features range health storage.
 *
 * sizeof(_nrf_obsv_frh_hdr_t) == 2 * sizeof(void *) (8 on the 32-bit targets),
 * which keeps the float array and the @c uint32_t counter matrix that follow
 * naturally aligned. @c p_min points at the caller's scale minimum table (not
 * copied). The header is followed by @c num_features floats of scale range
 * (max - min), then the 2 x bin_num counter matrix.
 *
 * Not intended for direct use outside of the metric implementation.
 */
typedef struct {
	const float *p_min;
	uint16_t num_features;
	uint8_t bin_num;
	uint8_t _pad;
} _nrf_obsv_frh_hdr_t;

_Static_assert(sizeof(_nrf_obsv_frh_hdr_t) == 2 * sizeof(void *),
	       "Layout changed; update NRF_EDGEAI_OBSV_FRH_STORAGE_BYTES and storage accessors");

/** @brief Snapshot rows: position, out-of-range count. */
#define NRF_EDGEAI_OBSV_FRH_NUM_ROWS 2

/**
 * @brief Minimum byte size of a features range health storage buffer for @p n_features features.
 *
 * Use with @ref nrf_edgeai_obsv_metric_frh_create to size a caller-supplied buffer.
 * The buffer must be aligned to at least @c sizeof(uint32_t) bytes (pointer alignment
 * on the targets; on a 64-bit host, 8 bytes).
 */
#define NRF_EDGEAI_OBSV_FRH_STORAGE_BYTES(n_features)                                              \
	(sizeof(_nrf_obsv_frh_hdr_t) + (size_t)(n_features) * sizeof(float) +                      \
	 (size_t)NRF_EDGEAI_OBSV_FRH_NUM_ROWS *                                                    \
		 CONFIG_NRF_EDGEAI_OBSV_FEATURES_RANGE_HEALTH_BIN_NUM * sizeof(uint32_t))

/**
 * @brief Initialize a features range health metric using caller-provided storage.
 *
 * Consumes the input-feature stream (@ref nrf_edgeai_obsv_update_features). Compares
 * every feature value with the range the model was trained on and accumulates two
 * @c bin_num histograms. With @c pos = (f - min) / (max - min), so 0 is the training
 * minimum and 1 the training maximum:
 *
 * - row 0, position: one count per monitored feature value, @c pos clipped to
 *   [0, 1] and binned uniformly; values outside the range fall in the first or the
 *   last bin; NaN is not counted;
 * - row 1, out-of-range count: one count per frame, binned by how many features lie
 *   outside [0, 1] (NaN included), the last bin taking that many or more.
 *
 * Row 1 sums to the number of frames. A feature whose scale has @c max <= min carries
 * no range and is not monitored. The metric reports no configuration.
 *
 * The vector fed to @ref nrf_edgeai_obsv_update_features must be the one the scales
 * belong to, in the model's raw units before its own scaling:
 *
 * - the input features, when @c p_edgeai->model.uses_as_input.features.input is set;
 *   the scales are @c p_edgeai->input.scale.f32.p_min / @c p_max;
 * - the extracted (DSP) features, when
 *   @c p_edgeai->model.uses_as_input.features.extracted is set; the scales are
 *   @c p_edgeai->p_dsp->features.meta.f32.p_min / @c p_max.
 *
 * The scale tables must be float (the @c f32 members); if the model's tables are
 * integer-typed (@c i8, @c i16, @c i32), pass float copies.
 *
 * @param metric      Metric descriptor to fill. Must not be NULL.
 * @param buf         Buffer of at least NRF_EDGEAI_OBSV_FRH_STORAGE_BYTES(n_features)
 *                    bytes, aligned to at least @c sizeof(uint32_t). Must not be NULL.
 * @param n_features  Length of the feature vector (> 0). Updates of another length are
 *                    ignored.
 * @param p_scale_min Per-feature training minimum, @p n_features floats. Used by
 *                    reference, not copied: it must stay valid for the lifetime of
 *                    the metric (a @c static @c const table).
 * @param p_scale_max Per-feature training maximum, @p n_features floats. Only read
 *                    during this call, to compute the range; need not outlive it.
 */
void nrf_edgeai_obsv_metric_frh_create(nrf_edgeai_obsv_metric_t *metric, void *buf,
				       uint16_t n_features, const float *p_scale_min,
				       const float *p_scale_max);

#endif /* CONFIG_NRF_EDGEAI_OBSV_METRIC_FEATURES_RANGE_HEALTH */

#if defined(CONFIG_NRF_EDGEAI_OBSV_METRIC_EPISODE_LC_HIST)

/**
 * @name Episode length bin profiles
 * Values of @c CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_LEN_PROFILE. Macros, not an
 * enum, so they can be compared in preprocessor conditionals.
 * @{
 */
/**
 * @brief Equal-width bins: 1, 2, 3, ..., the last bin is LEN_BINS and longer.
 *
 * One inference per bin by default. With
 * @c CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_LINEAR_TOP_BIN set, each bin is
 * @c ceil(LINEAR_TOP_BIN / LEN_BINS) inferences wide instead (10 bins and 30: 1, 4, 7, ..., 28+).
 */
#define NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_LINEAR    0
/** @brief 1, 2, 3, then two bins per octave up to 15, then two octaves per bin from 16. */
#define NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_UNIVERSAL 1
/** @brief One octave per bin: 1, 2-3, 4-7, 8-15, ... */
#define NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_OCTAVE    2
/** @brief Lower bounds passed to @ref nrf_edgeai_obsv_metric_elch_create. */
#define NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_CUSTOM    3
/** @} */

/** @brief Number of episode length bins (columns of the histogram). */
#define NRF_EDGEAI_OBSV_ELCH_LEN_BINS  CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_LEN_BINS
/** @brief Number of mean confidence bins per class. */
#define NRF_EDGEAI_OBSV_ELCH_CONF_BINS CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_CONF_BINS

/** @brief Layout of the config row reported by the episode length-confidence histogram. */
enum nrf_edgeai_obsv_elch_config {
	/** @brief Length bin profile, one of the NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_* values. */
	NRF_EDGEAI_OBSV_ELCH_CFG_LEN_PROFILE = 0,
	/** @brief Flicker tolerance, in bridged frames (EPISODE_LC_HIST_TOL). */
	NRF_EDGEAI_OBSV_ELCH_CFG_TOL = 1,
	/**
	 * @brief First of @ref NRF_EDGEAI_OBSV_ELCH_LEN_BINS values: the lower bound, in
	 * inferences, of each length bin. The first is 1, they strictly increase, and the
	 * last bin takes its bound and every longer episode.
	 */
	NRF_EDGEAI_OBSV_ELCH_CFG_LEN_BOUNDS = 2,
};

/** @brief Number of config values (columns of the single config row). */
#define NRF_EDGEAI_OBSV_ELCH_CFG_COUNT                                                             \
	(NRF_EDGEAI_OBSV_ELCH_CFG_LEN_BOUNDS + NRF_EDGEAI_OBSV_ELCH_LEN_BINS)

/**
 * @brief Header (config/state fields) for the episode length-confidence histogram storage.
 *
 * Shared between the storage macro and the metric implementation.
 * sizeof(_nrf_obsv_elch_hdr_t) == 4 * NRF_EDGEAI_OBSV_ELCH_CFG_COUNT + 20, which keeps
 * the uint16_t counter matrix that immediately follows naturally aligned. @c cfg is
 * @c int32_t so the snapshot can point at it directly. The running episode is
 * @c cur_class, its length @c cur_len and the running mean @c cur_mean of its top-1
 * probabilities. @c cur_miss counts the mismatching frames bridged since its last
 * matching frame; the @c alt_* fields hold the trailing run of one class among them
 * (length and running mean), which starts the next episode if the tolerance runs out.
 *
 * Not intended for direct use outside of the metric implementation.
 */
typedef struct {
	int32_t cfg[NRF_EDGEAI_OBSV_ELCH_CFG_COUNT];
	float cur_mean;
	uint32_t cur_len;
	float alt_mean;
	uint16_t num_classes;
	uint16_t cur_class;
	uint16_t alt_class;
	uint8_t cur_miss;
	uint8_t alt_len;
} _nrf_obsv_elch_hdr_t;

_Static_assert(sizeof(_nrf_obsv_elch_hdr_t) == 4 * NRF_EDGEAI_OBSV_ELCH_CFG_COUNT + 20,
	       "Layout changed; update NRF_EDGEAI_OBSV_ELCH_STORAGE_BYTES and storage accessors");

/**
 * @brief Minimum byte size of an episode length-confidence histogram storage buffer.
 *
 * The counters are a @c (n_classes * CONF_BINS) x LEN_BINS matrix of @c uint16_t,
 * saturating at @c UINT16_MAX. Use with @ref nrf_edgeai_obsv_metric_elch_create to size
 * a caller-supplied buffer. The buffer must be aligned to at least @c sizeof(uint32_t)
 * bytes; the size is rounded up to a multiple of 4, so a buffer declared as an array of
 * @c uint32_t of @c NRF_EDGEAI_OBSV_ELCH_STORAGE_BYTES(n) / 4 words is large enough.
 */
#define NRF_EDGEAI_OBSV_ELCH_STORAGE_BYTES(n_classes)                                              \
	(sizeof(_nrf_obsv_elch_hdr_t) + ((((size_t)(n_classes) * NRF_EDGEAI_OBSV_ELCH_CONF_BINS *  \
					   NRF_EDGEAI_OBSV_ELCH_LEN_BINS * sizeof(uint16_t)) +     \
					  3U) &                                                    \
					 ~(size_t)3U))

/**
 * @brief Initialize an episode length-confidence histogram metric using caller-provided storage.
 *
 * Consumes the class-probability stream (@ref nrf_edgeai_obsv_update_probs). An
 * episode is a run of consecutive inferences with the same dominant class (argmax).
 * Up to @c CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_TOL consecutive mismatching inferences
 * are bridged without ending it and count neither into its length nor into its mean;
 * one more ends it, and the trailing bridged frames of the class that broke it start
 * the next episode together with the breaking frame. This is the rule of the streak
 * rows of the class predictions distribution; with the default tolerance of 0 any
 * change of the dominant class ends the episode. When an episode ends, the metric
 * increments exactly one cell of a @c (num_classes * CONF_BINS) x LEN_BINS matrix:
 *
 * - row @c class * CONF_BINS + conf_bin, where @c conf_bin bins the episode's mean
 *   top-1 probability uniformly over [0, 1] (a mean of 1 lands in the last bin);
 * - column @c len_bin, the length bin of the episode's inference count under
 *   @c CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_LEN_PROFILE (the last bin is open-ended).
 *
 * Only the running episode is kept (class, length, running mean of top-1 probabilities,
 * and the bridged run); both bins are computed when it ends. The counters are
 * @c uint16_t: a cell stops at @c UINT16_MAX instead of wrapping, and the snapshot
 * reports them as @ref NRF_EDGEAI_OBSV_COUNTS_U16. The episode still
 * running at snapshot time is not counted. A reset clears the counters and the running
 * episode, so the first episode after a reset starts at the first inference after it.
 *
 * Reports its configuration as one config row (@ref nrf_edgeai_obsv_elch_config): the
 * length profile, the flicker tolerance and the lower bound of every length bin.
 *
 * @param metric    Metric descriptor to fill. Must not be NULL.
 * @param buf       Buffer of at least NRF_EDGEAI_OBSV_ELCH_STORAGE_BYTES(n_classes)
 *                  bytes, aligned to at least @c sizeof(uint32_t). Must not be NULL.
 * @param n_classes Number of model output classes (> 0).
 * @param p_custom_len_bounds Lower bounds of the length bins for the custom profile,
 *                  @ref NRF_EDGEAI_OBSV_ELCH_LEN_BINS values. Bound @c i is the
 *                  shortest episode, in inferences, of bin @c i: the first is 1, they
 *                  strictly increase, and none exceeds @c INT32_MAX (they are
 *                  reported in the config row). The last bin takes its bound and every
 *                  longer episode. Only read during this call: the metric keeps its
 *                  own copy, so the table need not outlive it. Must not be NULL when
 *                  @c CONFIG_NRF_EDGEAI_OBSV_EPISODE_LC_HIST_LEN_PROFILE is
 *                  @ref NRF_EDGEAI_OBSV_ELCH_LEN_PROFILE_CUSTOM, and must be NULL for
 *                  the other profiles, which compute their bounds. Checked with
 *                  @c assert().
 *
 * @code
 *   static const uint32_t len_bounds[NRF_EDGEAI_OBSV_ELCH_LEN_BINS] = {
 *           1, 2, 3, 5, 8, 12, 16, 64,
 *   };
 *
 *   nrf_edgeai_obsv_metric_elch_create(&elch, elch_buf, n_classes, len_bounds);
 * @endcode
 */
void nrf_edgeai_obsv_metric_elch_create(nrf_edgeai_obsv_metric_t *metric, void *buf,
					uint16_t n_classes, const uint32_t *p_custom_len_bounds);

#endif /* CONFIG_NRF_EDGEAI_OBSV_METRIC_EPISODE_LC_HIST */

#ifdef __cplusplus
}
#endif

#endif /* NRF_EDGEAI_OBSV_METRICS_H */

/**
 * @}
 */
