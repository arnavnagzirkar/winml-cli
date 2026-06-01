# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Unit tests for sysinfo.hardware — CPU, GPU, NPU, RAM hardware models."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_cim(props: dict) -> MagicMock:
    """Build a mock CimInstance whose try_get_property / get_property reads ``props``."""
    mock = MagicMock()
    mock.try_get_property.side_effect = lambda key, type_, default: props.get(key, default)
    mock.get_property.side_effect = lambda key, type_: props[key]
    return mock


def _make_pnp(props: dict, extra: dict | None = None) -> MagicMock:
    """Build a mock PnpDevice whose property accessors read ``props`` / ``extra``."""
    extra = extra or {}
    mock = MagicMock()
    mock.try_get_property.side_effect = lambda key, type_, default: props.get(key, default)
    mock.get_property.side_effect = lambda key, type_: props[key]
    mock.get_extra_property.side_effect = lambda key, type_: extra[key]
    return mock


# ---------------------------------------------------------------------------
# get_vendor_id_device_id_from_pnp_id
# ---------------------------------------------------------------------------


class TestGetVendorIdDeviceIdFromPnpId:
    """Tests for the PNP device-ID parsing helper."""

    def test_standard_pci_format(self) -> None:
        """Standard PCI\\VEN_XXXX&DEV_XXXX format parses hex IDs."""
        from winml.modelkit.sysinfo.hardware import get_vendor_id_device_id_from_pnp_id

        vendor_id, device_id = get_vendor_id_device_id_from_pnp_id(
            r"PCI\VEN_10DE&DEV_2684&SUBSYS_40D010DE&REV_A1\4&3417FA61&0&0008"
        )
        assert vendor_id == 0x10DE
        assert device_id == 0x2684

    def test_intel_gpu_pci_format(self) -> None:
        """Intel GPU PNP device ID parses correctly."""
        from winml.modelkit.sysinfo.hardware import get_vendor_id_device_id_from_pnp_id

        vendor_id, device_id = get_vendor_id_device_id_from_pnp_id(
            r"PCI\VEN_8086&DEV_9A49&SUBSYS_15471043&REV_01\3&11583659&0&10"
        )
        assert vendor_id == 0x8086
        assert device_id == 0x9A49

    def test_qualcomm_acpi_format_quirk1(self) -> None:
        """ACPI\\QCOMXXXX format uses ASCII-encoded vendor/device IDs."""
        from winml.modelkit.sysinfo.hardware import get_vendor_id_device_id_from_pnp_id

        vendor_id, device_id = get_vendor_id_device_id_from_pnp_id(r"ACPI\QCOM0001\4")
        # "QCOM" little-endian bytes: Q=0x51, C=0x43, O=0x4F, M=0x4D
        assert vendor_id == int.from_bytes(b"QCOM", byteorder="little")
        # "0001" little-endian bytes
        assert device_id == int.from_bytes(b"0001", byteorder="little")

    def test_qualcomm_ven_qcom_quirk2(self) -> None:
        """PCI\\VEN_QCOM&DEV_XXXX format uses ASCII-encoded IDs."""
        from winml.modelkit.sysinfo.hardware import get_vendor_id_device_id_from_pnp_id

        vendor_id, device_id = get_vendor_id_device_id_from_pnp_id(
            r"PCI\VEN_QCOM&DEV_0C40\0"
        )
        assert vendor_id == int.from_bytes(b"QCOM", byteorder="little")
        assert device_id == int.from_bytes(b"0C40", byteorder="little")

    def test_invalid_format_raises_value_error(self) -> None:
        """PNP IDs with no VEN_ segment raise ValueError."""
        from winml.modelkit.sysinfo.hardware import get_vendor_id_device_id_from_pnp_id

        with pytest.raises(ValueError, match="Invalid PNPDeviceID format"):
            get_vendor_id_device_id_from_pnp_id("USB\\ROOT_HUB30\\4&1234&0&0")

    def test_missing_dev_segment_raises_value_error(self) -> None:
        """PNP IDs with VEN_ but no DEV_ segment raise ValueError."""
        from winml.modelkit.sysinfo.hardware import get_vendor_id_device_id_from_pnp_id

        with pytest.raises(ValueError, match="Invalid PNPDeviceID format"):
            get_vendor_id_device_id_from_pnp_id(r"PCI\VEN_10DE&SUBSYS_0000\0")

    def test_qualcomm_acpi_wrong_segment_length_raises(self) -> None:
        """ACPI\\QCOM IDs with segment != 8 chars raise ValueError."""
        from winml.modelkit.sysinfo.hardware import get_vendor_id_device_id_from_pnp_id

        with pytest.raises(ValueError, match="Invalid Qualcomm NPU PNPDeviceID format"):
            get_vendor_id_device_id_from_pnp_id(r"ACPI\QCOM00\0")


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


class TestCPU:
    """Tests for the CPU class."""

    def test_constructor_reads_properties(self) -> None:
        """CPU constructor extracts Name, Manufacturer, cores, threads, arch."""
        from winml.modelkit.sysinfo.hardware import CPU

        cim = _make_cim(
            {
                "Name": "Intel Core i9-13900K",
                "Manufacturer": "GenuineIntel",
                "NumberOfCores": 24,
                "NumberOfLogicalProcessors": 32,
                "Architecture": 9,  # x64
            }
        )
        cpu = CPU(cim)

        assert cpu.name == "Intel Core i9-13900K"
        assert cpu.manufacturer == "GenuineIntel"
        assert cpu.core_count == 24
        assert cpu.thread_count == 32
        assert cpu.architecture == CPU.Architecture.x64

    def test_to_dict_keys_and_values(self) -> None:
        """to_dict() produces the expected camelCase keys."""
        from winml.modelkit.sysinfo.hardware import CPU

        cim = _make_cim(
            {
                "Name": "AMD EPYC 9654",
                "Manufacturer": "AuthenticAMD",
                "NumberOfCores": 96,
                "NumberOfLogicalProcessors": 192,
                "Architecture": 9,
            }
        )
        d = CPU(cim).to_dict()

        assert d["name"] == "AMD EPYC 9654"
        assert d["manufacturer"] == "AuthenticAMD"
        assert d["coreCount"] == 96
        assert d["threadCount"] == 192
        assert d["architecture"] == "x64"

    def test_arm64_architecture(self) -> None:
        """Architecture value 12 maps to ARM64."""
        from winml.modelkit.sysinfo.hardware import CPU

        cim = _make_cim(
            {
                "Name": "Qualcomm Oryon",
                "Manufacturer": "Qualcomm",
                "NumberOfCores": 12,
                "NumberOfLogicalProcessors": 12,
                "Architecture": 12,  # ARM64
            }
        )
        cpu = CPU(cim)
        assert cpu.architecture == CPU.Architecture.ARM64

    def test_unknown_architecture_defaults(self) -> None:
        """Missing architecture field defaults to UNKNOWN (-1)."""
        from winml.modelkit.sysinfo.hardware import CPU

        cim = _make_cim(
            {
                "Name": "Mystery CPU",
                "Manufacturer": "Unknown Co",
                "NumberOfCores": 4,
                "NumberOfLogicalProcessors": 4,
                # Architecture missing — try_get_property returns default -1
            }
        )
        cpu = CPU(cim)
        assert cpu.architecture == CPU.Architecture.UNKNOWN

    def test_get_all_mocks_cim_instance(self) -> None:
        """CPU.get_all() creates one CPU per CimInstance returned."""
        from winml.modelkit.sysinfo.hardware import CPU

        cim1 = _make_cim(
            {
                "Name": "Core i7",
                "Manufacturer": "Intel",
                "NumberOfCores": 8,
                "NumberOfLogicalProcessors": 16,
                "Architecture": 9,
            }
        )
        cim2 = _make_cim(
            {
                "Name": "Core i5",
                "Manufacturer": "Intel",
                "NumberOfCores": 6,
                "NumberOfLogicalProcessors": 12,
                "Architecture": 9,
            }
        )
        with patch(
            "winml.modelkit.sysinfo.hardware.CimInstance.get_by_class_name",
            return_value=[cim1, cim2],
        ):
            cpus = CPU.get_all()

        assert len(cpus) == 2
        assert cpus[0].name == "Core i7"
        assert cpus[1].name == "Core i5"

    def test_get_all_passes_property_whitelist(self) -> None:
        """CPU.get_all() passes the _CIM_PROPERTIES whitelist to CimInstance."""
        from winml.modelkit.sysinfo.hardware import CPU

        with patch(
            "winml.modelkit.sysinfo.hardware.CimInstance.get_by_class_name",
            return_value=[],
        ) as mock:
            CPU.get_all()

        mock.assert_called_once()
        _, kwargs = mock.call_args
        assert set(CPU._CIM_PROPERTIES).issubset(set(kwargs.get("properties", [])))


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


class TestGPU:
    """Tests for the GPU class."""

    def test_constructor_reads_properties(self) -> None:
        """GPU constructor extracts Name, manufacturer, driver, VRAM, and IDs."""
        from winml.modelkit.sysinfo.hardware import GPU

        cim = _make_cim(
            {
                "Name": "NVIDIA GeForce RTX 4090",
                "AdapterCompatibility": "NVIDIA",
                "DriverVersion": "31.0.15.5121",
                "AdapterRAM": 24 * 1024 * 1024 * 1024,  # 24 GiB in bytes
                "PNPDeviceID": r"PCI\VEN_10DE&DEV_2684\0",
            }
        )
        gpu = GPU(cim)

        assert gpu.name == "NVIDIA GeForce RTX 4090"
        assert gpu.manufacturer == "NVIDIA"
        assert gpu.driver_version == "31.0.15.5121"
        assert gpu.vram_mib == 24 * 1024
        assert gpu.vendor_id == 0x10DE
        assert gpu.device_id == 0x2684

    def test_to_dict_keys(self) -> None:
        """to_dict() produces the expected camelCase keys."""
        from winml.modelkit.sysinfo.hardware import GPU

        cim = _make_cim(
            {
                "Name": "Intel Arc A770",
                "AdapterCompatibility": "Intel",
                "DriverVersion": "31.0.101.5084",
                "AdapterRAM": 16 * 1024 * 1024 * 1024,
                "PNPDeviceID": r"PCI\VEN_8086&DEV_56A0\0",
            }
        )
        d = GPU(cim).to_dict()

        assert "name" in d
        assert "manufacturer" in d
        assert "driverVersion" in d
        assert "vramMib" in d
        assert "vendorId" in d
        assert "deviceId" in d

    def test_get_all_filters_non_pci_acpi(self) -> None:
        """GPU.get_all() excludes devices whose PNP ID is not PCI\\ or ACPI\\."""
        from winml.modelkit.sysinfo.hardware import GPU

        pci_cim = _make_cim(
            {
                "Name": "Real GPU",
                "AdapterCompatibility": "NVIDIA",
                "DriverVersion": "1.0",
                "AdapterRAM": 8 * 1024 * 1024 * 1024,
                "PNPDeviceID": r"PCI\VEN_10DE&DEV_1234\0",
            }
        )
        rdp_cim = _make_cim(
            {
                "Name": "RDP Adapter",
                "AdapterCompatibility": "",
                "DriverVersion": "1.0",
                "AdapterRAM": 0,
                "PNPDeviceID": "TERMINALHUB\\{GUID}\\RDPADAPTER",
            }
        )
        with patch(
            "winml.modelkit.sysinfo.hardware.CimInstance.get_by_class_name",
            return_value=[pci_cim, rdp_cim],
        ):
            gpus = GPU.get_all()

        assert len(gpus) == 1
        assert gpus[0].name == "Real GPU"

    def test_get_all_includes_acpi_gpu(self) -> None:
        """GPU.get_all() includes ACPI-bus GPUs (e.g. integrated Qualcomm)."""
        from winml.modelkit.sysinfo.hardware import GPU

        acpi_cim = _make_cim(
            {
                "Name": "Qualcomm Adreno",
                "AdapterCompatibility": "Qualcomm",
                "DriverVersion": "30.0.0.1000",
                "AdapterRAM": 0,
                "PNPDeviceID": r"ACPI\QCOM0C96\0",
            }
        )
        with patch(
            "winml.modelkit.sysinfo.hardware.CimInstance.get_by_class_name",
            return_value=[acpi_cim],
        ):
            gpus = GPU.get_all()

        assert len(gpus) == 1
        assert gpus[0].name == "Qualcomm Adreno"

    def test_vram_converted_to_mib(self) -> None:
        """AdapterRAM in bytes is divided by 1 MiB."""
        from winml.modelkit.sysinfo.hardware import GPU

        cim = _make_cim(
            {
                "Name": "Test GPU",
                "AdapterCompatibility": "Test",
                "DriverVersion": "1.0",
                "AdapterRAM": 4 * 1024 * 1024 * 1024,  # 4 GiB
                "PNPDeviceID": r"PCI\VEN_1002&DEV_73BF\0",
            }
        )
        gpu = GPU(cim)
        assert gpu.vram_mib == 4096


# ---------------------------------------------------------------------------
# NPU
# ---------------------------------------------------------------------------


class TestNPU:
    """Tests for the NPU class."""

    def test_constructor_reads_properties(self) -> None:
        """NPU constructor extracts name, manufacturer, driver, and IDs."""
        from winml.modelkit.sysinfo.hardware import NPU

        pnp = _make_pnp(
            {
                "Name": "Qualcomm(R) AI Accelerator",
                "Manufacturer": "Qualcomm",
                "PNPDeviceID": r"ACPI\QCOM0001\0",
            },
            extra={"DEVPKEY_Device_DriverVersion": "2.0.0.1"},
        )
        npu = NPU(pnp)

        assert npu.name == "Qualcomm(R) AI Accelerator"
        assert npu.manufacturer == "Qualcomm"
        assert npu.driver_version == "2.0.0.1"
        assert npu.vendor_id == int.from_bytes(b"QCOM", byteorder="little")

    def test_to_dict_keys(self) -> None:
        """to_dict() produces the expected camelCase keys."""
        from winml.modelkit.sysinfo.hardware import NPU

        pnp = _make_pnp(
            {
                "Name": "NPU Device",
                "Manufacturer": "ACME",
                "PNPDeviceID": r"PCI\VEN_1234&DEV_5678\0",
            },
            extra={"DEVPKEY_Device_DriverVersion": "1.0"},
        )
        d = NPU(pnp).to_dict()

        assert "name" in d
        assert "manufacturer" in d
        assert "driverVersion" in d
        assert "vendorId" in d
        assert "deviceId" in d

    def test_get_all_delegates_to_pnp_device(self) -> None:
        """NPU.get_all() uses PnpDevice.get_by_class_name_with_properties."""
        from winml.modelkit.sysinfo.hardware import NPU

        pnp = _make_pnp(
            {
                "Name": "Test NPU",
                "Manufacturer": "TestCo",
                "PNPDeviceID": r"ACPI\QCOM0001\0",
            },
            extra={"DEVPKEY_Device_DriverVersion": "1.2.3"},
        )
        with patch(
            "winml.modelkit.sysinfo.hardware.PnpDevice.get_by_class_name_with_properties",
            return_value=[pnp],
        ) as mock:
            npus = NPU.get_all()

        mock.assert_called_once_with("ComputeAccelerator")
        assert len(npus) == 1
        assert npus[0].name == "Test NPU"

    def test_get_all_returns_empty_when_no_npus(self) -> None:
        """NPU.get_all() returns [] when no ComputeAccelerator devices found."""
        from winml.modelkit.sysinfo.hardware import NPU

        with patch(
            "winml.modelkit.sysinfo.hardware.PnpDevice.get_by_class_name_with_properties",
            return_value=[],
        ):
            npus = NPU.get_all()

        assert npus == []


# ---------------------------------------------------------------------------
# RAM
# ---------------------------------------------------------------------------


class TestRAM:
    """Tests for the RAM class."""

    def test_constructor_reads_properties(self) -> None:
        """RAM constructor extracts Capacity, Speed, and Manufacturer."""
        from winml.modelkit.sysinfo.hardware import RAM

        cim = _make_cim(
            {
                "Capacity": 16 * 1024 * 1024 * 1024,  # 16 GiB
                "Speed": 4800,
                "Manufacturer": "Samsung",
            }
        )
        ram = RAM(cim)

        assert ram.capacity_mib == 16 * 1024
        assert ram.speed_mt == 4800
        assert ram.manufacturer == "Samsung"

    def test_capacity_converted_to_mib(self) -> None:
        """Capacity in bytes is divided by 1 MiB."""
        from winml.modelkit.sysinfo.hardware import RAM

        cim = _make_cim({"Capacity": 8 * 1024 * 1024 * 1024, "Speed": 3200, "Manufacturer": "SK"})
        ram = RAM(cim)
        assert ram.capacity_mib == 8192

    def test_to_dict_keys_and_values(self) -> None:
        """to_dict() produces expected camelCase keys."""
        from winml.modelkit.sysinfo.hardware import RAM

        cim = _make_cim(
            {"Capacity": 32 * 1024 * 1024 * 1024, "Speed": 5600, "Manufacturer": "Micron"}
        )
        d = RAM(cim).to_dict()

        assert d["capacityMib"] == 32 * 1024
        assert d["speedMt"] == 5600
        assert d["manufacturer"] == "Micron"

    def test_get_all_creates_one_ram_per_module(self) -> None:
        """RAM.get_all() creates one RAM instance per CimInstance."""
        from winml.modelkit.sysinfo.hardware import RAM

        cim1 = _make_cim({"Capacity": 8 * 1024**3, "Speed": 4800, "Manufacturer": "A"})
        cim2 = _make_cim({"Capacity": 8 * 1024**3, "Speed": 4800, "Manufacturer": "B"})
        with patch(
            "winml.modelkit.sysinfo.hardware.CimInstance.get_by_class_name",
            return_value=[cim1, cim2],
        ):
            modules = RAM.get_all()

        assert len(modules) == 2
        assert modules[0].manufacturer == "A"
        assert modules[1].manufacturer == "B"
