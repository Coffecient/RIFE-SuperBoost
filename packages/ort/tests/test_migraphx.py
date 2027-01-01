# SPDX-License-Identifier: MIT
"""Exercise both ORT plugin routes without loading native AMD libraries."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import onnxruntime as ort

from rife_superboost_ort import Frame, Interpolator
from rife_superboost_ort._runtime.backends import migraphx as mgx
from rife_superboost_ort._runtime.sessions import CPU, open_sessions


def gpu(provider, *, discrete=False, vendor=0x1002):
    metadata = {"Description": "test GPU", "Discrete": str(int(discrete))}
    device = SimpleNamespace(type=ort.OrtHardwareDeviceType.GPU, vendor_id=vendor, device_id=0x1900,
                             metadata=metadata)
    return SimpleNamespace(ep_name=provider, device=device, ep_metadata={"version": "1"})


class PluginTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.graphs = SimpleNamespace(directory=self.root, encoder_sha256="a" * 64, synthesis_sha256="b" * 64,
                                      spec=Mock(), check_metadata=Mock())
        self.graphs.spec.padded_wh.return_value = (256, 128)
        self.enterContext(patch("rife_superboost_ort._runtime.sessions.load_graphs", return_value=self.graphs))

    def test_linux_plugin_and_already_registered_device(self):
        plugin = SimpleNamespace(get_ep_names=lambda: [mgx.MIGRAPHX],
                                 get_library_paths=lambda: [str(self.root / "libmigraphx-ep.so")])
        dev = gpu(mgx.MIGRAPHX)
        with (patch.object(mgx, "sys", SimpleNamespace(platform="linux")),
              patch.dict("sys.modules", onnxruntime_ep_migraphx=plugin),
              patch.object(ort, "get_available_providers", side_effect=[[CPU], [CPU, mgx.MIGRAPHX]]),
              patch.object(ort, "register_execution_provider_library") as register,
              patch.object(ort, "get_ep_devices", return_value=[dev])):
            self.assertEqual(mgx.select_device(), (dev, 0))
            self.assertEqual(mgx.select_device(), (dev, 0))
            register.assert_called_once_with(mgx.MIGRAPHX, str(self.root / "libmigraphx-ep.so"))
            self.assertEqual(mgx.provider_options(dev, self.graphs, "encoder", (256, 128), None),
                             {"precompile_at_load": "0"})

    def test_windows_prefers_discrete_and_never_selects_another_vendor(self):
        apu, card = gpu(mgx.AMDGPU), gpu(mgx.AMDGPU, discrete=True)
        other = gpu(mgx.AMDGPU, discrete=True, vendor=0x10DE)
        with (patch.object(mgx, "sys", SimpleNamespace(platform="win32")),
              patch.object(mgx, "_winml_library", return_value=self.root / "amdgpu-ep.dll"),
              patch.object(ort, "get_available_providers", side_effect=[[CPU]] + [[CPU, mgx.AMDGPU]] * 3),
              patch.object(ort, "register_execution_provider_library") as register,
              patch.object(ort, "get_ep_devices", return_value=[other, apu, card])):
            self.assertEqual(mgx.select_device(), (card, 1))
            self.assertEqual(mgx.select_device(device_index=0), (apu, 0))
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                mgx.select_device(device_id=0x1900)
            card.device.device_id = 0x744C
            self.assertEqual(mgx.select_device(device_id=0x744C), (card, 1))
            register.assert_called_once_with(mgx.AMDGPU, str(self.root / "amdgpu-ep.dll"))

    def test_explicit_only_and_no_cpu_fallback(self):
        with (patch.object(ort, "get_available_providers", return_value=[CPU, mgx.MIGRAPHX, mgx.AMDGPU]),
              patch.object(ort, "get_ep_devices", return_value=[]) as devices,
              patch("rife_superboost_ort._runtime.sessions._session") as create):
            self.assertEqual(open_sessions(self.root, 160, 90).info.provider, CPU)
            with self.assertRaisesRegex(ValueError, "TensorRT"):
                open_sessions(self.root, 160, 90, backend="migraphx", acceleration=self.root)
            devices.assert_not_called()
            create.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "No AMD GPU"):
                open_sessions(self.root, 160, 90, backend="migraphx")
            create.assert_not_called()

    def test_missing_linux_library_does_not_register_a_different_plugin(self):
        plugin = SimpleNamespace(get_ep_names=lambda: [mgx.MIGRAPHX], get_library_paths=lambda: [])
        with (patch.dict("sys.modules", onnxruntime_ep_migraphx=plugin),
              self.assertRaisesRegex(RuntimeError, "did not provide")):
            mgx._linux_library()

    def test_cache_separates_graph_size_and_plugin(self):
        dev = gpu(mgx.AMDGPU)
        library = self.root / "amdgpu-ep.dll"
        library.touch()
        dev.ep_metadata["library_path"] = str(library)

        def cache(role="encoder", size=(256, 128), driver="1", index=0):
            root = mgx.cache_root(dev, index, driver, self.root)
            config = mgx.provider_options(dev, self.graphs, role, size, root)
            self.assertEqual(config["profile"], "migraphx")
            path = Path(config["cache_dir"])
            self.assertTrue(path.is_dir() and path.is_relative_to(self.root.resolve()))
            return path

        first = cache()
        self.assertEqual(first, cache())
        self.assertNotEqual(first, cache("synthesis"))
        self.assertNotEqual(first, cache(size=(128, 128)))
        self.assertNotEqual(first, cache(driver="2"))
        self.assertNotEqual(first, cache(index=1))
        with self.assertRaisesRegex(RuntimeError, "driver"):
            cache(driver=None)
        library.write_bytes(b"updated")
        self.assertNotEqual(first, cache())
        before_update = cache()
        dev.ep_metadata["version"] = "2"
        self.assertNotEqual(before_update, cache())
        second = cache()
        self.graphs.encoder_sha256 = "c" * 64
        self.assertNotEqual(second, cache())

    def test_plugin_session_checks_routing_and_actual_partition(self):
        dev = gpu(mgx.AMDGPU)

        def session(path, options, *, providers, enable_fallback):
            self.assertIsNone(providers)
            self.assertFalse(enable_fallback)
            options.add_provider_for_devices.assert_called_once_with(
                [dev], {"profile": "migraphx", "precompile_at_load": "0"})
            options.add_session_config_entry.assert_any_call("session.disable_cpu_ep_fallback", "1")
            options.add_free_dimension_override_by_name.assert_any_call("width", 256)
            options.add_free_dimension_override_by_name.assert_any_call("height", 128)
            run = Mock()
            run.get_provider_options.return_value = {mgx.AMDGPU: {"profile": profile, "precompile_at_load": "0"}}
            run.get_provider_graph_assignment_info.return_value = [SimpleNamespace(ep_name=p) for p in assigned]
            names = (["image", "feature"] if Path(path).stem == "encoder" else
                     ["image0", "image1", "feature0", "feature1", "timestep", "output"])
            run.get_inputs.return_value = [
                SimpleNamespace(name=n, type="tensor(float16)" if n.startswith(("image", "output")) else "tensor(float)")
                for n in names]
            run.get_outputs.return_value = []
            return run

        with (patch.object(mgx, "select_device", return_value=(dev, 0)),
              patch.object(mgx, "driver_version", return_value="1"),
              patch.object(ort, "SessionOptions", side_effect=Mock),
              patch.object(ort, "InferenceSession", side_effect=session)):
            profile, assigned = "migraphx", [mgx.AMDGPU]
            info = open_sessions(self.root, 201, 99, backend="migraphx").info
            self.assertEqual((info.execution, info.provider, info.device_name), ("migraphx", mgx.AMDGPU, "test GPU"))
            assigned.append(CPU)
            with self.assertRaisesRegex(RuntimeError, "not fully assigned"):
                open_sessions(self.root, 201, 99, backend="migraphx")
            profile, assigned = "auto", [mgx.AMDGPU]
            with self.assertRaisesRegex(RuntimeError, "provider settings"):
                open_sessions(self.root, 201, 99, backend="migraphx")


class BindingTests(unittest.TestCase):
    def test_device_slots_shared_and_only_misses_uploaded(self):
        # ORT allocators are mocked, not the cache, worker, request queue or binding code.
        memory = SimpleNamespace(device_vendor_id=0x1002, device_mem_type=ort.OrtDeviceMemoryType.DEFAULT)
        sessions = SimpleNamespace(info=SimpleNamespace(execution="migraphx", padded_wh=(256, 128)),
                                   encoder=Mock(), synthesis=Mock())
        sessions.encoder.get_output_memory_infos.return_value = [memory]
        outputs = []

        def binding():
            io = Mock()
            outputs.append(io)
            io.get_outputs.return_value = [SimpleNamespace(numpy=lambda: np.zeros((1, 3, 128, 256), np.float16))]
            return io

        sessions.synthesis.io_binding.side_effect = binding
        slots = [Mock() for _ in range(6)]
        with (patch("rife_superboost_ort._runtime.interpolator.open_sessions", return_value=sessions),
              patch.object(ort.OrtValue, "ortvalue_from_shape_and_type", side_effect=slots) as allocate,
              Interpolator(".", width=201, height=99, backend="migraphx") as rsb):
            a, b, c = (Frame(i, np.full((3, 99, 201), i + 1, np.float16)) for i in range(3))
            rsb.interpolate(a, b, .25)
            ab = rsb.submit(a, b, .75)
            bc = rsb.submit(b, c)
            bc.result()
            ab.result()
        self.assertEqual(allocate.call_count, 6)
        self.assertTrue(all(call.kwargs["memory_info"] is memory for call in allocate.call_args_list))
        for i, image in enumerate(slots[:3]):
            image.update_inplace.assert_called_once()
            pixels = image.update_inplace.call_args.args[0]
            np.testing.assert_array_equal(pixels[0, :, :99, :201], i + 1)
            self.assertFalse(pixels[:, :, 99:, :].any() or pixels[:, :, :, 201:].any())
        self.assertEqual(sessions.encoder.run_with_iobinding.call_count, 3)
        self.assertEqual(sessions.synthesis.run_with_iobinding.call_count, 3)
        for io, pair in zip(outputs, ((0, 1), (0, 1), (1, 2)), strict=True):
            for side, index in enumerate(pair):
                io.bind_ortvalue_input.assert_any_call(f"image{side}", slots[index])
                io.bind_ortvalue_input.assert_any_call(f"feature{side}", slots[index + 3])
            io.bind_output.assert_called_once_with("output", "cpu")
