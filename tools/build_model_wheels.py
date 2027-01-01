# SPDX-License-Identifier: MIT
"""Build portable RIFE model wheels and the optional Windows TensorRT backend."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages/ort/src"))
from rife_superboost_ort._runtime.models import SUPPORTED, digest, load_graphs, model_package


def build_tensorrt(source: Path, fused: Path, output: Path) -> Path:
    """Include the plugin once per SM, not once per model."""
    package = "rsb_tensorrt_cu13"
    with TemporaryDirectory() as tmp:
        project = Path(tmp)
        data = project / package
        data.mkdir()
        (data / "__init__.py").touch()
        for model_id, precision in SUPPORTED:
            if precision != "coarse012":
                continue
            bundle = fused / model_id
            standard = load_graphs(source / model_id)
            load_graphs(bundle, standard)
            plugin = json.loads((bundle / "plugin.json").read_text(encoding="utf-8"))
            if plugin["sha256"] != digest(bundle / "rsb_trt_warp.dll") or not plugin["multiscale"]:
                raise ValueError(f"Invalid multi-model plugin in {bundle}")
            target = data / f"sm{plugin['sm']}"
            if target.exists():
                if plugin != json.loads((target / "plugin.json").read_text(encoding="utf-8")):
                    raise ValueError(f"Inconsistent plugin for {target.name}")
            else:
                target.mkdir()
                for name in ("rsb_trt_warp.dll", "plugin.json"):
                    shutil.copyfile(bundle / name, target / name)
            graph = target / model_id
            graph.mkdir()
            for name in ("encoder.onnx", "synthesis.onnx", "export.json"):
                shutil.copyfile(bundle / name, graph / name)
            load_graphs(graph, standard)
        shutil.copyfile(ROOT / "models/licenses/practical-rife/LICENSE", data / "LICENSE.Practical-RIFE")
        shutil.copyfile(ROOT / "LICENSE", project / "LICENSE")
        return build_wheel(project, ROOT / "packages/tensorrt-cu13", output, windows=True)


def build(model_id: str, source: Path, output: Path) -> Path:
    package = model_package(model_id)
    with TemporaryDirectory() as tmp:
        project = Path(tmp)
        data = project / package
        data.mkdir()
        (data / "__init__.py").touch()
        for name in ("encoder.onnx", "synthesis.onnx", "export.json", "LICENSE.Practical-RIFE"):
            shutil.copyfile(source / model_id / name, data / name)
        if load_graphs(data).spec.model_id != model_id:
            raise ValueError(f"Wrong model in {source / model_id}")
        if not (data / "LICENSE.Practical-RIFE").read_text(encoding="utf-8").strip():
            raise ValueError(f"Missing Practical-RIFE license for {model_id}")
        return build_wheel(project, ROOT / "packages/models" / model_id, output)


def build_wheel(project: Path, config: Path, output: Path, *, windows=False) -> Path:
    shutil.copyfile(config / "pyproject.toml", project / "pyproject.toml")
    options = {"--build-option": ["--plat-name=win_amd64"]} if windows else {}
    subprocess.run([sys.executable, "-c",
                    f"from setuptools.build_meta import build_wheel; build_wheel('dist', {options!r})"],
                   cwd=project, check=True)
    wheel, = (project / "dist").glob("*.whl")
    output.mkdir(parents=True, exist_ok=True)
    return Path(shutil.copyfile(wheel, output / wheel.name))


def main():
    models = sorted(name for name, precision in SUPPORTED if precision == "coarse012")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=models, action="append", help="Repeat to select models; default: all")
    parser.add_argument("--source", type=Path, default=ROOT / "build/ort")
    parser.add_argument("--tensorrt", type=Path, help="Build only the backend wheel from the fusion root")
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    if args.tensorrt:
        print(build_tensorrt(args.source, args.tensorrt, args.output))
        return
    for model_id in args.model or models:
        print(build(model_id, args.source, args.output))


if __name__ == "__main__":
    main()
