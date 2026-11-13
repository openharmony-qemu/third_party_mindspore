#!/usr/bin/env python3
"""Regenerate the checked-in OHOS schema and NNACL SIMD headers."""

import argparse
import pathlib
import re
import subprocess


def generate_schema(source, flatc, version):
    actual = subprocess.check_output([flatc, "--version"], text=True).strip()
    if actual != "flatc version " + version:
        raise RuntimeError(f"Expected flatc {version}, got {actual}")
    schema = source / "mindspore-lite/schema"
    names = ["ops_types.fbs", "ops.fbs", "model.fbs", "gpu_cache.fbs"]
    for inner in (False, True):
        output = schema / "inner" if inner else schema
        output.mkdir(exist_ok=True)
        options = ["--gen-mutable", "--reflect-names", "--gen-object-api", "--reflect-types"] if inner else []
        subprocess.run([flatc, *options, "-o", str(output), "-I", str(schema), "-c", "-b",
                        *(str(schema / name) for name in names)], check=True)


def generate_simd(source, cmake, work):
    nnacl = source / "mindspore-lite/src/litert/kernel/cpu/nnacl_c"
    original = (nnacl / "CMakeLists.txt").read_text(encoding="utf-8")
    prefix, separator, _ = original.partition("if(ENABLE_CPU AND NOT MSVC)")
    if not separator or "generate_simd_header_code()" not in prefix:
        raise RuntimeError("NNACL SIMD generation section changed; review the OHOS generator")
    prefix = re.sub(r"(?m)^(?:cmake_minimum_required|project|include_directories)\([^\n]*\)\n", "", prefix)
    generated = nnacl / "include/nnacl_c"
    prefix = re.sub(r"(?m)^set\(NNACL_DIR [^\n]*", f'set(NNACL_DIR "{nnacl.as_posix()}")', prefix)
    prefix = re.sub(r"(?m)^set\(NNACL_SIMD_DIR [^\n]*", f'set(NNACL_SIMD_DIR "{generated.as_posix()}")', prefix)
    work.mkdir(parents=True, exist_ok=True)
    script = work / "generate_simd.cmake"
    script.write_bytes(prefix.encode("utf-8"))
    subprocess.run([cmake, "-P", str(script)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flatc", required=True)
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--flatc-version", default="25.2.10")
    parser.add_argument("--source", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    parser.add_argument("--work-dir", type=pathlib.Path)
    args = parser.parse_args()
    source = args.source.resolve()
    generate_schema(source, args.flatc, args.flatc_version)
    work = args.work_dir.resolve() if args.work_dir else source / "build/ohos-codegen"
    generate_simd(source, args.cmake, work)
    print("Generated OHOS schema and NNACL SIMD headers")


if __name__ == "__main__":
    main()
