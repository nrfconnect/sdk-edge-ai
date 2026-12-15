.. _release_notes_addon_v310:

Release notes for Edge AI Add-On v3.1.0
#######################################

.. contents::
   :local:
   :depth: 2

This page tracks changes and updates as compared to |EAI| v3.0.0.

You can also view detailed changelog pages for:

* :ref:`Axon NPU <axon_npu_changelog>`
* :ref:`nRF Edge AI Lib <nrf_edgeai_changelog>`

For the list of potential issues, see the :ref:`known_issues` page.

Changelog
*********

This release is based on the |NCS| release v3.4.3.

* Updated:

  * Axon NPU to v2.1.1.
  * ``edge-impulse-sdk-zephyr`` revision in the |EAI| west manifest to v1.97.3.
  * Order of outputs in the :ref:`Person Detection application <app_person_detection>` to match the new Axon NPU output order.

* Fixed:

  * NCSDK-41900: Build failure in the :ref:`Hello Edge Impulse sample application <hello_ei_sample>` when using the Axon NPU model variant.

* Removed:

  * The :file:`prj_release_no_ble.conf` build type for the ``nrf54l15tag/nrf54l15/cpuapp`` board target in the :ref:`Gesture Recognition application <app_gesture_recognition>`.
