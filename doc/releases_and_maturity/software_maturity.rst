.. _software_maturity:

Software maturity
#################

.. contents::
   :local:
   :depth: 2


The table on this page lists the maturity levels for |EAI| v|release_version|, based on |NCS| v|ncs_version_number|.
The maturity can change between add-on releases.
See the :ref:`release_notes` for announcements.

Maturity definitions follow the |NCS| categories documented in the :ref:`nrf:software_maturity` page:

* **Supported** -- Implemented, maintained, and suitable for product development.
* **Not supported (--)** -- Not implemented or not maintained for this add-on.
* **Experimental** -- Available for development and evaluation, but not recommended for production.
  Interfaces and behavior may change between releases.

Library and integration maturity
********************************

The following tables list the maturity of on-device components per SoC series.

.. role:: subitem
   :class: sub-item

.. role:: maturitygroup
   :class: maturity-group-title

.. tabs::

   .. group-tab:: nRF54L Series

      .. list-table:: On-device component maturity
         :header-rows: 1
         :widths: 36 32 32
         :class: edge-ai-maturity

         * - Component
           - `nRF54LM20B SoC <nRF54LM20B>`_
           - :ref:`Other nRF54L Series SoCs <nrf:ug_nrf54l>`
         * - :maturitygroup:`Edge AI solution support`
           -
           -
         * - :ref:`nrf_edgeai_lib`
           - Supported
           - Supported [1]_
         * - :subitem:`With Axon NPU models`
           - Supported
           - --
         * - :subitem:`With Neuton CPU models`
           - Supported
           - Supported [1]_
         * - :ref:`Axon NPU driver <lib_axon>`
           - Supported
           - --
         * - :subitem:`Compiled TFLite model inference`
           - Supported
           - --
         * - :subitem:`Axon DSP intrinsics`
           - Supported
           - --
         * - :ref:`edge_impulse_integration`
           - Experimental
           - Experimental [1]_
         * - :subitem:`With CPU inference`
           - Experimental
           - Experimental [1]_
         * - :subitem:`With Axon NPU inference`
           - Experimental
           - --
         * - :maturitygroup:`Edge AI feature support`
           -
           -
         * - :ref:`Model observability <nrf_edgeai_obsv_lib>`
           - Experimental
           - Experimental [1]_

   .. group-tab:: nRF54H Series

      .. list-table:: On-device component maturity
         :header-rows: 1
         :widths: 36 64
         :class: edge-ai-maturity

         * - Component
           - :ref:`nRF54H20 SoC <nrf:ug_nrf54h>`
         * - :maturitygroup:`Edge AI solution support`
           -
         * - :ref:`nrf_edgeai_lib`
           - Supported
         * - :subitem:`With Axon NPU models`
           - --
         * - :subitem:`With Neuton CPU models`
           - Supported
         * - :ref:`Axon NPU driver <lib_axon>`
           - --
         * - :subitem:`Compiled TFLite model inference`
           - --
         * - :subitem:`Axon DSP intrinsics`
           - --
         * - :ref:`edge_impulse_integration`
           - Experimental [1]_
         * - :subitem:`With CPU inference`
           - Experimental [1]_
         * - :subitem:`With Axon NPU inference`
           - --
         * - :maturitygroup:`Edge AI feature support`
           -
         * - :ref:`Model observability <nrf_edgeai_obsv_lib>`
           - Experimental [1]_

   .. group-tab:: nRF71 Series

      .. list-table:: On-device component maturity
         :header-rows: 1
         :widths: 36 32 32
         :class: edge-ai-maturity

         * - Component
           - `nRF7120E SoC <nRF7120E>`_
           - :ref:`Other nRF71 Series SoCs <nrf:ug_nrf71>`
         * - :maturitygroup:`Edge AI solution support`
           -
           -
         * - :ref:`nrf_edgeai_lib`
           - Supported
           - Supported [1]_
         * - :subitem:`With Axon NPU models`
           - Supported
           - --
         * - :subitem:`With Neuton CPU models`
           - Supported [1]_
           - Supported [1]_
         * - :ref:`Axon NPU driver <lib_axon>`
           - Supported
           - --
         * - :subitem:`Compiled TFLite model inference`
           - Supported
           - --
         * - :subitem:`Axon DSP intrinsics`
           - Supported
           - --
         * - :ref:`edge_impulse_integration`
           - Experimental [1]_
           - Experimental [1]_
         * - :subitem:`With CPU inference`
           - Experimental [1]_
           - Experimental [1]_
         * - :subitem:`With Axon NPU inference`
           - --
           - --
         * - :maturitygroup:`Edge AI feature support`
           -
           -
         * - :ref:`Model observability <nrf_edgeai_obsv_lib>`
           - Experimental
           - Experimental [1]_

   .. group-tab:: nRF91 Series

      .. list-table:: On-device component maturity
         :header-rows: 1
         :widths: 64 36
         :class: edge-ai-maturity

         * - Component
           - :ref:`nRF91 Series SoCs <nrf:ug_nrf91>`
         * - :maturitygroup:`Edge AI solution support`
           -
         * - :ref:`nrf_edgeai_lib`
           - Supported [1]_
         * - :subitem:`With Axon NPU models`
           - --
         * - :subitem:`With Neuton CPU models`
           - Supported [1]_
         * - :ref:`Axon NPU driver <lib_axon>`
           - --
         * - :subitem:`Compiled TFLite model inference`
           - --
         * - :subitem:`Axon DSP intrinsics`
           - --
         * - :ref:`edge_impulse_integration`
           - Experimental [1]_
         * - :subitem:`With CPU inference`
           - Experimental [1]_
         * - :subitem:`With Axon NPU inference`
           - --
         * - :maturitygroup:`Edge AI feature support`
           -
         * - :ref:`Model observability <nrf_edgeai_obsv_lib>`
           - Experimental [1]_

.. [1] The support is not verified.
   The feature runs on the Arm Cortex-M33 CPU, so it is expected to work regardless of the SoC.

Tool maturity
*************

The following table lists the maturity of host-side tools.
These tools do not depend on the target SoC.

.. list-table:: Host tool maturity
   :header-rows: 1
   :widths: 25 60 15

   * - Tool
     - Scope
     - Maturity
   * - Axon NPU simulator
     - Host-based software simulator for Axon NPU enabling models development and testing without hardware.
     - Supported
   * - Axon NPU TFLite compiler
     - Host-side compilation of TFLite models into Axon model artifacts.
     - Supported
   * - :ref:`Data Forwarder Host tool <data_forwarder_host_tool>`
     - Desktop GUI for receiving, visualizing, and exporting sensor data from the data forwarder protocol.
     - Experimental
