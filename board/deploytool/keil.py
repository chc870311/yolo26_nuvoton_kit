"""Write the Keil uVision project (uvprojx / uvoptx / scatter) for a generated firmware tree.

The templates in firmware/keil/ are the Nuvoton ObjectDetection_YOLOv8n project with the
target name, defines, include path and file groups replaced by {{placeholders}}: device,
pack, compiler (AC6) and optimisation level stay exactly as Nuvoton ships them.  The debugger
is the exception: Keil numbers its debug drivers per installation (TOOLS.INI TDRVn), so the
Nu-Link entry is looked up on this PC instead of trusting the template's number.
"""

from __future__ import annotations

import ntpath
import os
from pathlib import Path

from .manifest import DeployError

# FileType codes used by uVision
_FT = {".c": 1, ".s": 2, ".lib": 4, ".h": 5, ".hpp": 5, ".cpp": 8, ".cc": 8}

# BSP-relative files (backslash paths, relative to the BSP root)
BSP_GROUPS = {
    "CMSIS": [
        r"Library\Device\Nuvoton\M55M1\Source\startup_M55M1.c",
        r"Library\Device\Nuvoton\M55M1\Source\system_M55M1.c",
    ],
    "Driver": [
        r"Library\StdDriver\src\uart.c", r"Library\StdDriver\src\retarget.c",
        r"Library\StdDriver\src\ccap.c", r"Library\StdDriver\src\clk.c",
        r"Library\StdDriver\src\sys.c", r"Library\StdDriver\src\gpio.c",
        r"Library\StdDriver\src\npu\ethosu_device_u55_u65.c",
        r"Library\StdDriver\src\npu\ethosu_driver.c", r"Library\StdDriver\src\npu\ethosu_pmu.c",
        r"Library\StdDriver\src\ebi.c", r"Library\StdDriver\src\spi.c",
        r"Library\StdDriver\src\pdma.c",
    ],
    "Lib": [
        r"ThirdParty\tflite_micro\Lib\tflu.lib",
        r"Library\CMSIS\Lib\Keil\cmsis_nn.lib",
        r"Library\CMSIS\Lib\Keil\cmsis_dsp.lib",
    ],
    "ArmMLApi": [
        r"ThirdParty\ml-embedded-evaluation-kit\source\application\api\common\source\Model.cc",
        r"ThirdParty\ml-embedded-evaluation-kit\source\application\api\common\source\TensorFlowLiteMicro.cc",
        r"ThirdParty\ml-embedded-evaluation-kit\source\math\PlatformMath.cc",
        r"ThirdParty\ml-embedded-evaluation-kit\source\profiler\Profiler.cc",
    ],
}

# only needed to drive the LCD (gen_project.py --display)
BSP_DISPLAY_ONLY = {r"Library\StdDriver\src\ebi.c", r"Library\StdDriver\src\spi.c",
                    r"Library\StdDriver\src\pdma.c"}
LOCAL_DISPLAY_ONLY = {r"vendor\nuvoton\Device\Display\Display.c", r"vendor\nuvoton\Device\Display\drv_pdma.c",
                      r"vendor\nuvoton\Device\Display\LCD\LCD_FSA506.c",
                      r"vendor\nuvoton\Device\Display\LCD\LCD_ILI9341.c",
                      r"vendor\nuvoton\Device\Display\LCD\LCD_LT7381.c"}

# project-relative files (relative to the generated project root)
LOCAL_GROUPS = {
    "Application": [
        r"app\main.cpp", r"app\BoardInit.cpp", r"app\Yolo26Model.cpp",
        r"app\yolo26_postprocess.cpp", r"app\yolo26_preprocess.cpp", r"app\yolo26_draw.cpp",
        r"app\y26_kernels.cpp",
    ],
    "Generated": [
        r"generated\model_config.hpp", r"generated\labels.cpp", r"generated\model_data.cpp",
    ],
    "NPU": [
        r"vendor\nuvoton\NPU\ethosu_cpu_cache.c", r"vendor\nuvoton\NPU\ethosu_npu_init.c",
        r"vendor\nuvoton\NPU\ethosu_profiler.c",
    ],
    "ProfilerCounter": [r"vendor\nuvoton\ProfilerCounter\pmu_counter.c"],
    "Device": [
        r"vendor\nuvoton\Device\ImageSensor\ImageSensor.c",
        r"vendor\nuvoton\Device\ImageSensor\Sensor\Sensor_HM1055.c",
        r"vendor\nuvoton\Device\ImageSensor\Sensor\SWI2C.c",
        r"vendor\nuvoton\Device\Display\Display.c",
        r"vendor\nuvoton\Device\Display\Font8_16.c",
        r"vendor\nuvoton\Device\Display\drv_pdma.c",
        r"vendor\nuvoton\Device\Display\LCD\LCD_FSA506.c",
        r"vendor\nuvoton\Device\Display\LCD\LCD_ILI9341.c",
        r"vendor\nuvoton\Device\Display\LCD\LCD_LT7381.c",
    ],
}

BSP_INCLUDES = [
    r"Library\CMSIS\Core\Include",
    r"Library\Device\Nuvoton\M55M1\Include",
    r"Library\CMSIS\DSP\Include",
    r"Library\StdDriver\inc",
    r"Library\StdDriver\inc\npu",
    r"ThirdParty\tflite_micro",
    r"ThirdParty\tflite_micro\_deps\tensorflow-flatbuffers-src\include",
    r"ThirdParty\tflite_micro\_deps\tensorflow-gemlowp-src",
    r"ThirdParty\ml-embedded-evaluation-kit\source\application\api\common\include",
    r"ThirdParty\ml-embedded-evaluation-kit\source\log\include",
    r"ThirdParty\ml-embedded-evaluation-kit\source\math\include",
    r"ThirdParty\ml-embedded-evaluation-kit\source\application\main\include",
    r"ThirdParty\ml-embedded-evaluation-kit\source\profiler\include",
]

LOCAL_INCLUDES = [
    r"app", r"generated", r"vendor\nuvoton", r"vendor\nuvoton\Device\include",
    r"vendor\nuvoton\NPU", r"vendor\nuvoton\NPU\include", r"vendor\nuvoton\ProfilerCounter\include",
]

# Files that the BSP checkout must contain.  The CMSIS-NN / -DSP .lib files ship prebuilt
# with the BSP; if they are missing they can be rebuilt from the listed Keil projects.
BSP_MUST_EXIST = [
    r"Library\Device\Nuvoton\M55M1\Include\M55M1.h",
    r"ThirdParty\tflite_micro\Lib\tflu.lib",
    r"ThirdParty\ml-embedded-evaluation-kit\source\application\api\common\source\Model.cc",
]
BSP_BUILT_LIBS = {
    r"Library\CMSIS\Lib\Keil\cmsis_nn.lib": r"Library\CMSIS\Lib\Keil\CMSIS_NN\CMSIS_NN.uvprojx",
    r"Library\CMSIS\Lib\Keil\cmsis_dsp.lib": r"Library\CMSIS\Lib\Keil\CMSIS_DSP\CMSIS_DSP.uvprojx",
}


def check_bsp(bsp: Path) -> list[str]:
    """Return warnings; raise if the BSP is clearly not an M55M1 BSP."""
    missing = [p for p in BSP_MUST_EXIST if not (bsp / p.replace("\\", os.sep)).is_file()]
    if missing:
        raise DeployError(f"{bsp} does not look like an M55M1 BSP (missing {missing[0]})")
    warnings = []
    for lib, proj in BSP_BUILT_LIBS.items():
        if not (bsp / lib.replace("\\", os.sep)).is_file():
            warnings.append(f"{lib} not found in the BSP -- rebuild it from {proj} before building")
    return warnings


# What firmware/keil/template.uv* carry (Nuvoton's PC): debugger #19 = Bin\Nu_Link.dll, and the
# Utilities (flash download) driver left at ULINK2 -- which is what "UV4 -f" then uses.
_TPL_NTSEL = "<nTsel>19</nTsel>"
_TPL_PMON = r"<pMon>Bin\Nu_Link.dll</pMon>"
_TPL_DRVSEL = "<DriverSelection>4102</DriverSelection>"
_TPL_FLASH2 = r"<Flash2>BIN\UL2V8M.DLL</Flash2>"


def keil_tools_ini(keil_dir: str | None = None) -> Path | None:
    cands = [Path(keil_dir)] if keil_dir else []
    cands += [Path(os.path.expandvars(r"%LOCALAPPDATA%\Keil_v5")), Path(r"C:\Keil_v5"), Path(r"C:\Keil")]
    for c in cands:
        if (c / "TOOLS.INI").is_file():
            return c / "TOOLS.INI"
    return None


def find_nulink(tools_ini: Path | None) -> tuple[int, str] | None:
    """(TDRV number, dll path) of the Nu-Link driver in TOOLS.INI [ARMADS] (the AC6 section).

    The Nuvoton installer registers the same Nu_Link.dll twice (NULink\\ and Bin\\); the
    NULink\\ entry is the one verified on the board (2026-10-14), so it wins when both exist."""
    if tools_ini is None:
        return None
    found: list[tuple[int, str]] = []
    section = ""
    for line in tools_ini.read_text(encoding="latin-1").splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line
        elif section == "[ARMADS]" and line.startswith("TDRV") and "=" in line:
            key, val = line.split("=", 1)
            dll = val.split("(", 1)[0].strip()
            if key[4:].isdigit() and ntpath.basename(dll).lower() == "nu_link.dll":
                found.append((int(key[4:]), dll))
    found.sort(key=lambda e: (not e[1].lower().startswith("nulink\\"), e[0]))
    return found[0] if found else None


def rel_from(keil_dir: Path, target: Path) -> str:
    try:
        r = os.path.relpath(target, keil_dir)
    except ValueError:
        raise DeployError(f"{target} and {keil_dir} are on different drives; Keil needs a relative path") from None
    return r.replace("/", "\\")


def _groups_xml(groups: list[tuple[str, list[str]]]) -> str:
    out = []
    for name, files in groups:
        out.append("        <Group>\r\n")
        out.append(f"          <GroupName>{name}</GroupName>\r\n")
        out.append("          <Files>\r\n")
        for f in files:
            ext = ntpath.splitext(f)[1].lower()
            out.append("            <File>\r\n")
            out.append(f"              <FileName>{ntpath.basename(f)}</FileName>\r\n")
            out.append(f"              <FileType>{_FT[ext]}</FileType>\r\n")
            out.append(f"              <FilePath>{f}</FilePath>\r\n")
            out.append("            </File>\r\n")
        out.append("          </Files>\r\n")
        out.append("        </Group>\r\n")
    return "".join(out)


def write_keil(project_root: Path, bsp: Path, templates: Path, name: str, arena_bytes: int,
               nulink: tuple[int, str] | None = None, display: bool = False,
               test_frame: bool = False) -> Path:
    """nulink: find_nulink() result; None keeps the template's debugger settings.
    display: list the LCD driver files (otherwise they stay out of the project).
    test_frame: parity build, add generated/test_frame.cpp."""
    keil_dir = project_root / "KEIL"
    keil_dir.mkdir(parents=True, exist_ok=True)
    (keil_dir / "release").mkdir(exist_ok=True)       # fromelf --bin output (after-build step)
    bsp_rel = rel_from(keil_dir, bsp)

    def b(p: str) -> str:
        return f"{bsp_rel}\\{p}"

    def loc(p: str) -> str:
        return f"..\\{p}"

    def bsp_group(g: str) -> list[str]:
        return [b(f) for f in BSP_GROUPS[g] if display or f not in BSP_DISPLAY_ONLY]

    def local_group(g: str) -> list[str]:
        return [loc(f) for f in LOCAL_GROUPS[g] if display or f not in LOCAL_DISPLAY_ONLY]

    groups = [("CMSIS", bsp_group("CMSIS")),
              ("Driver", bsp_group("Driver")),
              ("Application", local_group("Application")),
              ("Generated", local_group("Generated") + ([loc(r"generated\test_frame.cpp")] if test_frame else [])),
              ("Lib", bsp_group("Lib")),
              ("ArmMLApi", bsp_group("ArmMLApi")),
              ("NPU", local_group("NPU")),
              ("ProfilerCounter", local_group("ProfilerCounter")),
              ("Device", local_group("Device"))]

    defines = ", ".join(["NVT_VECTOR_ON_FLASH", "TF_LITE_STATIC_MEMORY", "ARM_MATH_DSP",
                         "ARM_NPU", f"ACTIVATION_BUF_SZ=0x{arena_bytes:08X}"])
    includes = ";".join([b(p) for p in BSP_INCLUDES] + [loc(p) for p in LOCAL_INCLUDES])

    proj = (templates / "template.uvprojx").read_bytes().decode("utf-8")
    proj = (proj.replace("{{NAME}}", name).replace("{{DEFINES}}", defines)
                .replace("{{INCLUDES}}", includes).replace("{{GROUPS}}", _groups_xml(groups)))
    assert "{{" not in proj
    opt = (templates / "template.uvoptx").read_bytes().decode("utf-8").replace("{{NAME}}", name)
    if nulink:
        # debug driver and flash-download driver both = Nu-Link.  DriverSelection is
        # 0x1000 + the TDRV number (4103 with TDRV7 is what the board was flashed with).
        num, dll = nulink
        for text, tpl in ((proj, _TPL_DRVSEL), (proj, _TPL_FLASH2), (opt, _TPL_NTSEL), (opt, _TPL_PMON)):
            if text.count(tpl) != 1:
                raise DeployError(f"Keil template changed: {tpl} not found exactly once")
        proj = (proj.replace(_TPL_DRVSEL, f"<DriverSelection>{0x1000 + num}</DriverSelection>")
                    .replace(_TPL_FLASH2, f"<Flash2>{dll}</Flash2>"))
        opt = opt.replace(_TPL_NTSEL, f"<nTsel>{num}</nTsel>").replace(_TPL_PMON, f"<pMon>{dll}</pMon>")
    (keil_dir / f"{name}.uvprojx").write_bytes(proj.encode("utf-8"))
    (keil_dir / f"{name}.uvoptx").write_bytes(opt.encode("utf-8"))

    sct = (templates / "M55M1.scatter.in").read_text(encoding="utf-8").replace("{{BSP}}", bsp_rel)
    (keil_dir / "M55M1.scatter").write_bytes(sct.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))

    (keil_dir / "Nu_Link_Driver.ini").write_bytes((templates / "Nu_Link_Driver.ini").read_bytes())

    # every referenced local file must exist in the generated tree
    for _, files in groups:
        for f in files:
            if f.startswith("..\\") and not f.startswith(bsp_rel):
                p = keil_dir / f.replace("\\", os.sep)
                if not p.exists():
                    raise DeployError(f"project references {f}, which was not generated")
    return keil_dir / f"{name}.uvprojx"
