# SPDX-License-Identifier: MIT
"""Stage or launch a private Windows PotPlayer + external SynthFilter host."""

import argparse
from configparser import ConfigParser
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages/ort/src"))
from rife_superboost_ort._runtime.models import SCALE8, SUPPORTED, load_graphs

BASE = ROOT / "build/ort"
OUT = BASE / "potplayer"
HOST = OUT / "host"
LOGS = OUT / "logs"
PROFILE = OUT / "appdata"
EXE = "PotPlayerMini64.exe"
SCRIPT = ROOT / "examples/ort_potplayer.vpy"
VS = ROOT / ".venv/Lib/site-packages/vapoursynth"
ORT = BASE / "m27a/site"
FUSED = BASE / "m54/m4"
CACHE = BASE / "pp"  # Keep the longest TensorRT engine name below MAX_PATH on this checkout.
DEFAULT_SDK = ROOT / ".dep/tensorrt/cu13/TensorRT-10.16.1.11/bin"


def require(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def stage_player(folder, config):
    """Keep the EXE name and external filter priority, never copy a user's history."""
    require(folder / EXE)
    if folder.resolve() == HOST.resolve():
        raise ValueError("Select the installed player, not the staged copy")
    settings = ConfigParser(interpolation=None, strict=False, allow_no_value=True)
    settings.optionxform = str
    settings.read_string(require(config).read_text(encoding="utf-16"))
    entry = next((settings[s] for s in settings.sections() if s.startswith("Override\\")
                  and settings[s].get("Name") == "VapourSynth Filter"), None)
    if entry is None or entry.get("Disabled") != "0":
        raise ValueError("Expected an enabled external VapourSynth Filter in the existing player profile")
    require(Path(entry["Path"]))
    for path in folder.iterdir():
        if path.name.lower() in {"uninstall.exe", "killpot64.exe"}:
            continue
        if path.is_file() and path.suffix.lower() in {".exe", ".dll", ".txt", ".wav"}:
            shutil.copy2(path, HOST / path.name)
        elif path.name in {"Module", "Language", "Skins", "Logos", "Menus", "PxShader", "IconPack"}:
            shutil.copytree(path, HOST / path.name, dirs_exist_ok=True)

    keys = {"LanguageIni", "IntDXVAD3D11", "IntDXVAUseMode", "UseSelfDxva", "VideoRen2", "UseHwHDR",
            "VideoTransformUseMode", "VideoPropertyHwFirst", "FrameDropOnDelay", "DmoDecoder", "MftDecoder"}
    lines = ["[Override\\0000]", *(f"{k}={v}" for k, v in entry.items()),
             "", "[Override\\0001]", "Type=-2", "", "[Settings]"]
    lines += [f"{k}={v}" for k, v in settings["Settings"].items() if k in keys]
    # PotPlayer's portable profile and its per-user profile have the same syntax.
    for parent in (HOST, PROFILE / "PotPlayerMini64"):
        parent.mkdir(parents=True, exist_ok=True)
        ini = parent / "PotPlayerMini64.ini"
        if not ini.exists():
            ini.write_text("\n".join(lines) + "\n", encoding="utf-16")

    # SynthFilter looks beside the process executable, not beside its AX or the VPY.
    formats = ("NV12", "YV12", "I420", "IYUV", "P010", "P016", "P210", "P216")
    lines = [f"ScriptFile={SCRIPT}", f"LogFile={LOGS / 'synthfilter.log'}", "RemoteControl=0"]
    lines += [f"InputFormat_{f}=1" for f in formats]
    lines += [f"InputFormat_{f}=0" for f in ("RGB24", "RGB32", "YV24", "Y410", "Y416")]
    (HOST / "vapoursynth_filter.ini").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return entry["Path"]


def stage_engines():
    """Seed only the four plans recorded for this ORT/TRT/GPU combination."""
    key = "ort-1.26.0-trt-101601-sm89"
    for height in (1080, 1440):
        run = json.loads((BASE / f"m54/host1-{height}.json").read_text(encoding="utf-8"))
        for name, record in run["plans"].items():
            relative = Path(name)
            if relative.anchor or ".." in relative.parts or relative.suffix != ".engine":
                raise ValueError(f"Unexpected engine path: {name}")
            src = BASE / "m54/cache" / key / relative
            with src.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                    raise ValueError(f"Engine differs from recorded M5.4 build: {name}")
            dest = CACHE / key / relative
            if len(str(dest)) >= 260:
                raise ValueError(f"Use a shorter engine cache path: {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)


def environment(sdk, model=None, *, native_4k=False):
    # A staged M5.4 install keeps its original plugin and plans unless a
    # model is explicitly selected. New installs use the per-model bundles.
    if native_4k:
        if model not in (None, "4.25-lite"):
            raise ValueError("Native 4K playback requires 4.25-lite")
        model = "4.25-lite"
    model_id = SCALE8.model_id if model is None else model
    if (model_id, "coarse012") not in SUPPORTED:
        raise ValueError(f"Unsupported ORT model: {model_id}")
    standard = load_graphs(BASE / model_id)
    if standard.spec.model_id != model_id:
        raise ValueError(f"Unexpected model in {standard.directory}")
    fused = FUSED if model is None and FUSED.is_dir() else BASE / "trt-fused" / model_id
    load_graphs(fused, standard)
    for path in (SCRIPT, VS / "vsscript.dll", ORT / "onnxruntime/capi/onnxruntime_providers_tensorrt.dll",
                 fused / "rsb_trt_warp.dll", fused / "plugin.json", sdk / "nvinfer_10.dll"):
        require(path)
    env = dict(os.environ, APPDATA=str(PROFILE), VSSCRIPT_PATH=str(VS / "vsscript.dll"),
                PYTHONPATH=os.pathsep.join(map(str, (ORT, ROOT / "packages/ort/src"))),
                PYTHONNOUSERSITE="1", NVIDIA_TF32_OVERRIDE="0", RSB_ORT_ROOT=str(ROOT),
                RSB_ORT_BACKEND="tensorrt", RSB_ORT_MODEL_DIR=str(standard.directory),
                RSB_ORT_NATIVE_4K="1" if native_4k else "0",
                RSB_ORT_ACCELERATION=str(fused), RSB_ORT_CACHE_DIR=str(CACHE),
                RSB_ORT_LOG=str(LOGS / "ort.jsonl"))
    env.pop("PYTHONHOME", None)
    env["PATH"] = os.pathsep.join((str(VS), str(sdk), env["PATH"]))
    return env


def warm_engines(env):
    """Build or reuse both sizes through VSScript before the first live graph."""
    script = OUT / "warmup.vpy"
    script.write_text(
        "import vapoursynth as vs\n"
        "from pathlib import Path\n"
        "h = int(height)\n"
        "VpsFilterSource = vs.core.std.BlankClip(width=h*16//9, height=h, length=2, "
        "format=vs.YUV420P10, fpsnum=30, fpsden=1).std.SetFrameProps(AVSF_SourceFrameNb=0, _Matrix=1)\n"
        "VpsFilterSourcePath = 'offline-warmup'\n"
        f"entry = Path({str(SCRIPT)!r})\n"
        "exec(compile(entry.read_bytes(), str(entry), 'exec'))\n", encoding="utf-8")
    env = dict(env, RSB_ORT_LOG=str(LOGS / "warmup.jsonl"))
    for height in ((2160,) if env["RSB_ORT_NATIVE_4K"] == "1" else (1080, 1440)):
        subprocess.run([str(VS / "vspipe.exe"), "-r", "1", "-a", f"height={height}",
                        str(script), "--"], env=env, cwd=HOST, check=True)


def prepare(args):
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise RuntimeError("Use the project .venv with VapourSynth R83")
    sdk = args.sdk.resolve()
    variables = environment(sdk, args.model)
    for folder in (HOST, LOGS, PROFILE):
        folder.mkdir(exist_ok=True, parents=True)
    ax = stage_player(args.player_dir, args.profile)
    if Path(variables["RSB_ORT_ACCELERATION"]) == FUSED:
        stage_engines()
    # Register Python only inside the staged APPDATA, not in the user's configuration.
    subprocess.run([sys.executable, "-B", "-m", "vapoursynth", "config"], env=variables, check=True)
    require(PROFILE / "vapoursynth/vapoursynth.toml")
    warm_engines(variables)
    settings = dict(sdk=str(sdk), filter=ax, model=args.model)
    (OUT / "paths.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    launcher = write_launchers()
    print(f"External SynthFilter: {ax}\nScript: {SCRIPT}\nStart: {launcher}\nLogs: {LOGS}")


def write_launchers():
    """Refresh drag-and-drop shortcuts without changing the staged default."""
    require(OUT / "paths.json")
    require(HOST / EXE)
    shortcuts = {"Start-ORT": "", "Start-4.25-lite-4K": "--native-4k "}
    for model, precision in SUPPORTED:
        if precision == "coarse012":
            shortcuts[f"Start-{model}"] = f"--model {model} "
    for name, options in shortcuts.items():
        (OUT / f"{name}.cmd").write_text(
            '@echo off\nsetlocal\ncd /d "%~dp0..\\..\\.."\n'
            f'".venv\\Scripts\\python.exe" -E -B "tools\\prepare_ort_potplayer.py" {options}--launch "%~f1"\n'
            'if errorlevel 1 pause\n', encoding="ascii")
    return OUT / "Start-ORT.cmd"


def launch(media, model=None, *, native_4k=False):
    paths = json.loads((OUT / "paths.json").read_text(encoding="utf-8"))
    sdk = Path(paths["sdk"])
    require(Path(paths["filter"]))
    require(HOST / "vapoursynth_filter.ini")
    require(PROFILE / "vapoursynth/vapoursynth.toml")
    if model is None and not native_4k:
        model = paths.get("model")
    env = environment(sdk, model, native_4k=native_4k)
    args = [str(require(HOST / EXE))]
    if media:
        args.append(str(require(Path(media)).resolve()))
    args.append("/new")
    process = subprocess.Popen(args, cwd=HOST, env=env)
    with (LOGS / "launcher.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(time=time(), pid=process.pid, script=str(SCRIPT), filter=paths["filter"],
                                     model_id=Path(env["RSB_ORT_MODEL_DIR"]).name, native_4k=native_4k)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player-dir", type=Path, default=Path(os.environ["ProgramFiles"]) / "DAUM/PotPlayer")
    parser.add_argument("--profile", type=Path,
                        default=Path(os.environ["APPDATA"]) / "PotPlayerMini64/PotPlayerMini64.ini")
    parser.add_argument("--sdk", type=Path, default=DEFAULT_SDK, help="TensorRT SDK bin directory for staging")
    parser.add_argument("--model", choices=sorted(m for m, p in SUPPORTED if p == "coarse012"),
                        help="Stage this model, or override it for one --launch without changing the staged default")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--launch", nargs="?", const="", metavar="VIDEO", help="Open an already staged copy")
    actions.add_argument("--launchers-only", action="store_true", help="Refresh shortcuts for an existing copy")
    parser.add_argument("--native-4k", action="store_true",
                        help="Use 4.25-lite at source resolution up to 4096x2160 for this launch only")
    args = parser.parse_args()
    if args.native_4k and (args.launch is None or args.model not in (None, "4.25-lite")):
        parser.error("--native-4k requires --launch and only supports 4.25-lite")
    if args.launchers_only:
        print(f"Launchers: {write_launchers().parent}")
    elif args.launch is None:
        prepare(args)
    else:
        launch(args.launch, args.model, native_4k=args.native_4k)
