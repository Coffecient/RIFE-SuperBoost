# SPDX-License-Identifier: MIT
"""Model contracts and graph provenance. No EP selection or native loading here."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import hashlib
from importlib.resources import files
import json
from pathlib import Path


_SCALE8 = (8, 8, 4, 2, 1)
_ORIGINAL = (16, 8, 4, 2, 1)
_LITE = (32, 16, 8, 4, 1)
# The first two warps use FP32 features. Keep the legacy Scale8 plugin names.
_COARSE_PLUGINS = {
    _SCALE8: ("CoarseWarp88", "CoarseWarp84"),
    _ORIGINAL: ("CoarseWarp", "CoarseWarp84"),
    _LITE: ("CoarseWarp", "CoarseWarp"),
}


@dataclass(frozen=True)
class ModelSpec:
    """Audited export contract. Conv pairs are (FP32, FP16) counts in graph order."""

    model_id: str
    precision: str
    scales: tuple[int, ...]
    alignment: int
    encoder_conv: tuple[int, int]
    synthesis_conv: tuple[int, int]
    geometry: str = "fp32"
    padding: str = "right-bottom-zero"

    @property
    def base_model(self) -> str:
        return self.model_id.removesuffix("-scale8")

    @property
    def extra_plugins(self) -> tuple[str, ...]:
        """In rewrite order, after the two FlowWarpPack replacements."""
        return (*_COARSE_PLUGINS[self.scales], "StagePack", "WarpBlend")

    @property
    def fusions(self) -> dict[str, int]:
        return {"FlowWarpPack": 2, **Counter(self.extra_plugins)}

    def padded_wh(self, width: int, height: int) -> tuple[int, int]:
        return width + (-width % self.alignment), height + (-height % self.alignment)

    def convolutions(self, role: str) -> tuple[int, int]:
        return self.encoder_conv if role == "encoder" else self.synthesis_conv

    def check_profile(self, profile: dict) -> None:
        if (profile["id"] != self.model_id or profile["stage_scale_denominators"] != list(self.scales)
                or profile.get("base_model", self.base_model) != self.base_model
                or profile.get("weights", "unchanged") != "unchanged"
                or profile["alignment"] != self.alignment or profile["geometry"] != self.geometry
                or profile["padding"] != self.padding):
            raise ValueError(f"Incompatible inference profile for {self.model_id}")

    def check_scales(self, scales: str) -> None:
        if not scales or not isinstance(scales, str) or json.loads(scales) != list(self.scales):
            raise ValueError(f"Incompatible ONNX scales for {self.model_id}")


SCALE8 = ModelSpec("4.25-scale8", "coarse012", _SCALE8, 128, (4, 0), (33, 22))
SUPPORTED = {(spec.model_id, spec.precision): spec for spec in (
    SCALE8,
    replace(SCALE8, model_id="4.26-scale8"),
    replace(SCALE8, model_id="4.25", scales=_ORIGINAL),
    replace(SCALE8, model_id="4.26", scales=_ORIGINAL),
    replace(SCALE8, model_id="4.25-lite", scales=_LITE),
)}
FUSIONS = SCALE8.fusions  # Original Scale8 descriptor for existing tools.
_FUSION_NAMES = frozenset(name for spec in SUPPORTED.values() for name in spec.fusions)


def model_package(model_id: str) -> str:
    if (model_id, "coarse012") not in SUPPORTED:
        raise ValueError(f"Unsupported model: {model_id}")
    return "rife_superboost_model_" + model_id.replace(".", "_").replace("-", "_")


def installed_model(model_id: str = SCALE8.model_id) -> Path:
    """Return the standard graph directory from an optional model wheel."""
    module = model_package(model_id)
    try:
        return Path(str(files(module)))
    except ModuleNotFoundError as exc:
        raise FileNotFoundError(
            f"Install the {module.replace('_', '-')} model wheel or pass a local model directory"
        ) from exc


def _fusion_counts(ops: dict) -> dict[str, int]:
    return {name: ops[name] for name in _FUSION_NAMES if name in ops}


@dataclass(frozen=True)
class Graphs:
    directory: Path
    checkpoint: str
    encoder_sha256: str
    synthesis_sha256: str
    spec: ModelSpec
    variant: str

    def check_metadata(self, role: str, metadata: dict) -> None:
        expected = dict(model_id=self.spec.model_id, role=role, precision=self.spec.precision,
                        geometry=self.spec.geometry, checkpoint_sha256=self.checkpoint)
        if not expected.items() <= metadata.items():
            raise ValueError(f"{role}: ONNX metadata disagrees with export.json")
        self.spec.check_scales(metadata.get("scales", ""))

    def check_partition(self, role: str, ops: Counter) -> None:
        fused = self.variant == "trt-fused" and role == "synthesis"
        if (ops.get("Conv") != sum(self.spec.convolutions(role))
                or _fusion_counts(ops) != (self.spec.fusions if fused else {})
                or (fused and ops.get("GridSample", 0))):
            raise RuntimeError(f"{role}: unexpected graph partition: {ops}")


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_graphs(directory: Path, source: Graphs | None = None) -> Graphs:
    """Read a standard export, or check a complete fusion derivative against its source."""
    directory = Path(directory).resolve()
    try:
        report = json.loads((directory / "export.json").read_text(encoding="utf-8"))
        spec = SUPPORTED.get((report["model_id"], report["precision"]))
        if spec is None or report["geometry"] != spec.geometry:
            raise ValueError(f"Incompatible model or precision in {directory}")
        spec.check_profile(report["profile"])
        if "scales" in report:
            spec.check_scales(report["scales"])
        hashes = {}
        for role in ("encoder", "synthesis"):
            entry = report["graphs"][role]
            conv = spec.convolutions(role)
            if (entry["file"] != f"{role}.onnx" or (entry["conv_fp32"], entry["conv_fp16"]) != conv
                    or entry["operators"]["Conv"] != sum(conv)
                    or (role == "encoder" and _fusion_counts(entry["operators"]))):
                raise ValueError(f"Invalid {role} graph or convolution precision in {directory}")
            hashes[role] = digest(directory / entry["file"])
            if hashes[role] != entry["sha256"]:
                raise ValueError(f"{role}.onnx does not match {directory / 'export.json'}")
        graphs = Graphs(directory, report["checkpoint_sha256"], hashes["encoder"], hashes["synthesis"],
                        spec, "standard" if source is None else "trt-fused")
        ops = report["graphs"]["synthesis"]["operators"]
        if source is None:
            if ("triton" in report or ops.get("GridSample") != len(spec.scales)
                    or _fusion_counts(ops)):
                raise ValueError("Expected the portable standard ONNX export")
        else:
            triton = report["triton"]
            if (source.variant != "standard" or source.spec != spec
                    or graphs.checkpoint != source.checkpoint or graphs.encoder_sha256 != source.encoder_sha256
                    or triton["source_sha256"] != source.synthesis_sha256):
                raise ValueError("Fusion graph is not derived from this standard export")
            if (triton["domain"] != "trt.plugins" or triton["packed_format"] != "HWC8"
                    or triton["scales"] != list(spec.scales[-2:]) or triton["planar"] is not False
                    or triton["extra_plugins"] != list(spec.extra_plugins)
                    or ops.get("GridSample", 0) or _fusion_counts(ops) != spec.fusions):
                raise ValueError("Expected all six TensorRT fusions")
        return graphs
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed export in {directory}: {exc}") from exc
