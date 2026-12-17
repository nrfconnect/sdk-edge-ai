.. _release_notes_addon_changelog:

Release notes for Edge AI Add-On main
#####################################

.. contents::
   :local:
   :depth: 2

This page tracks changes and updates as compared to the latest official release.

You can also view detailed changelog pages for:

* :ref:`Axon NPU <axon_npu_changelog>`
* :ref:`nRF Edge AI Lib <nrf_edgeai_changelog>`

For the list of potential issues, see the `known issues page on the main branch`_.

Changelog
*********

* Added:

  * Support for the ``nrf7120dk/nrf7120e/cpuapp`` board target in the :ref:`WW KWS <app_ww_kws>`, :ref:`Person detection <app_person_detection>`, and :ref:`Gesture recognition <app_gesture_recognition>` applications, running inference on the Axon NPU.
  * Support for model observability over Wi-Fi in the :ref:`WW KWS <app_ww_kws>` application on the nRF7120 DK.
    The device uploads data directly to Memfault over HTTPS.
    To enable it, use the :file:`observability_wifi.conf` and :file:`observability_wifi.overlay` files.
  * The :ref:`Model observability sample <model_observability_sample>`, which demonstrates how to send runtime statistics of a machine learning model to the cloud using Memfault.

* Updated:

  * The Bluetooth LE transport configuration for model observability in the :ref:`WW KWS <app_ww_kws>` application.
    It moved from the :file:`observability.conf` file to the new :file:`observability_ble.conf` file.
    To keep the previous behavior, build the application with the ``-DEXTRA_CONF_FILE="observability.conf;observability_ble.conf"`` option.

  * ``edge-impulse-sdk-zephyr`` in the west manifest to v1.95.28.
  * The :ref:`Hello Edge Impulse sample application <hello_ei_sample>` CPU model to version compatible with |EI| SDK.

* Removed:

  * The support for the ``nrf52dk/nrf52832``, ``nrf52840dk/nrf52840``, and ``nrf5340dk/nrf5340/cpuapp`` board targets in the following samples:

    * :ref:`runtime_classification_sample`
    * :ref:`runtime_anomaly_sample`
    * :ref:`runtime_regression_sample` -- removed ``nrf52dk/nrf52832``, ``nrf52840dk/nrf52840``, and ``nrf5340dk/nrf5340/cpuapp``.

  * The support for the ``thingy53/nrf5340/cpuapp`` board target in the :ref:`Gesture Recognition application <app_gesture_recognition>`.
  * The :file:`prj_release_no_ble.conf` build type for the ``nrf54l15tag/nrf54l15/cpuapp`` board target in the :ref:`Gesture Recognition application <app_gesture_recognition>`.
