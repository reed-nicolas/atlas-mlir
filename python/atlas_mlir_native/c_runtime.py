"""Link one Atlas host runtime when an application combines several regions."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

IMAGE_SECTION = ".atlas_images"

# An on-chip build defines ATLAS_IMAGE_SECTIONS when its linker script places
# IMAGE_SECTION in device-loaded memory instead of host memory.
_IMAGE_STORAGE = ("#ifndef ATLAS_IMAGE_STORAGE\n#ifdef ATLAS_IMAGE_SECTIONS\n"
                  f'#define ATLAS_IMAGE_STORAGE __attribute__((section("{IMAGE_SECTION}")))\n'
                  "#else\n#define ATLAS_IMAGE_STORAGE\n#endif\n#endif\n")


def program_array(symbol: str, binary: bytes) -> str:
    """Give identical final images one immutable C array in a combined source."""
    if not binary or len(binary) % 4:
        raise ValueError("program must contain complete instruction words")
    digest = sha256(binary).hexdigest()
    name, guard = "atlas_image_" + digest, "ATLAS_IMAGE_" + digest.upper()
    words = ",".join(f"0x{int.from_bytes(binary[i : i + 4], 'little'):08x}u" for i in range(0, len(binary), 4))
    return (
        f"#ifndef {guard}\n#define {guard}\n{_IMAGE_STORAGE}"
        f"static const uint32_t {name}[] ATLAS_IMAGE_STORAGE = {{{words}}};\n#endif\n"
        f"#define {symbol} {name}\n"
    )


HOST_RUNTIME_HEADERS = ("atlas_host_layout.h", "atlas_host.h")
RUNTIME_SHARED_FILES = tuple("runtime/" + name for name in (*HOST_RUNTIME_HEADERS, "atlas_host.c"))


def runtime_headers(runtime):
    """Read the public host ABI in the dependency order required by C packaging."""
    headers = {}
    for name in HOST_RUNTIME_HEADERS:
        path = runtime / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(runtime.resolve()):
            raise ValueError(f"selected Atlas runtime header is absent or unsafe: {name}")
        headers[name] = path.read_text()
    return headers


def runtime_members(headers: dict[str, str], source: str, linkage: str):
    """Keep standalone exports unchanged; separate exports share identical files.

    Region headers still contain the guarded public declarations. The application
    links ``runtime/atlas_host.c`` once, alongside all region translation units.
    This selects packaging only, never a different launch protocol or driver.
    """
    if linkage == "embedded":
        return {"atlas_host.c": source}, {}, {}
    if linkage != "separate":
        raise ValueError("runtime linkage must be embedded or separate")
    return (
        {},
        {
            **{"runtime/" + name: text.encode() for name, text in headers.items()},
            "runtime/atlas_host.c": source.encode(),
        },
        {"runtime_linkage": "separate", "runtime_source": "runtime/atlas_host.c"},
    )


@dataclass(frozen=True)
class CompiledCRegion:
    symbol: str
    header: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    files: dict[str, bytes]
    shared_files: tuple[str, ...]
    programs: tuple[str, ...]
    description: dict
    body_index: int | None = None


def launch_schedule(segments, launches):
    images = [segment["binary_sha256"] for segment in segments]
    runs = []
    for launch in launches:
        index = launch["body_index"]
        if type(index) is not int or not 0 <= index < len(images):
            raise ValueError("launch outside the compiled image list")
        if runs and runs[-1]["image"] == index:
            runs[-1]["count"] += 1
        else:
            runs.append(dict(image=index, count=1))
    return make_launch_schedule(images, [dict(repeat=1, runs=runs)])


def make_launch_schedule(images, groups):
    if not 1 <= len(images) <= 1024 or any(
        len(image) != 64 or set(image) - set("0123456789abcdef") for image in images
    ):
        raise ValueError("expected ordered program digests")
    total = 0
    seen = set()
    for group in groups:
        repeat = group["repeat"]
        if type(repeat) is not int or repeat < 1 or not group["runs"]:
            raise ValueError("expected a nonempty launch group")
        for run in group["runs"]:
            index, count = run["image"], run["count"]
            if type(index) is not int or not 0 <= index < len(images) or type(count) is not int or count < 1:
                raise ValueError("invalid image or launch count")
            seen.add(index)
            total += repeat * count
    if sum(len(group["runs"]) for group in groups) > 16384 or total >= 1 << 31 or len(seen) != len(images):
        raise ValueError("incomplete or oversized device launch schedule")
    return dict(schema="merlin.device_launch_schedule.v1", images=images, groups=groups, total_launches=total)
