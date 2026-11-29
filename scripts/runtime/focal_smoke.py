# SPDX-License-Identifier: BSD-3-Clause
"""Regression for real camera initialization, not a Python substitute for OIIO."""

import argparse
import io
import math
import struct
import subprocess
import zlib
from pathlib import Path

from common import ADAPTER, require, sha256, write_json

WIDTH, HEIGHT = 512, 342
X_NUM, X_DEN = 512000, 1419
CHECK = "xmp-rational-focal-length"


def float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def expected_cases():
    focal = 100.0 * float32(X_NUM / X_DEN) / 25.4
    guess = 1.2 * WIDTH
    return {
        "binary-exif-jpeg": (focal, 1),
        "no-metadata": (guess, 0),
        "decimal": (focal, 1),
        "rational": (focal, 1),
        "compressed-elements": (focal, 1),
        "two-rationals": (62.5 * float32(X_NUM / X_DEN) / 25.4, 1),
        "zero-denominator": (guess, 0),
        "invalid-denominator": (guess, 0),
        "invalid-focal": (guess, 0),
        "equivalent-precedence": (100.0 / 43.27 * math.hypot(WIDTH, HEIGHT), 1),
        "explicit-precedence": (900.0, 1),
    }


def chunk(kind, payload):
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def image_parts():
    # Identical RGBA pixels in every PNG. Metadata is the only variable.
    scanlines = bytearray()
    for y in range(HEIGHT):
        scanlines.append(0)
        for x in range(WIDTH):
            checker = 211 if (x // 17 + y // 19) % 2 else 43
            scanlines.extend(
                (checker, (x + y * 3) % 256, (checker + x) % 256, 255)
            )
    header = struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header), chunk(
        b"IDAT", zlib.compress(scanlines, 6)
    ) + chunk(b"IEND", b"")


def xmp_packet(focal, xres, equivalent=None, compressed=False, elements=False):
    fields = {
        "exif:FocalLength": focal,
        "exif:FocalPlaneXResolution": xres,
        "exif:FocalPlaneYResolution": "342000/947",
        "exif:FocalPlaneResolutionUnit": "2",
        "exif:PixelXDimension": str(WIDTH),
        "exif:PixelYDimension": str(HEIGHT),
        "tiff:ImageWidth": str(WIDTH),
        "tiff:ImageLength": str(HEIGHT),
        "tiff:Orientation": "1",
    }
    if equivalent is not None:
        fields["exif:FocalLengthIn35mmFilm"] = equivalent
    opening = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" '
        'xmlns:exif="http://ns.adobe.com/exif/1.0/" '
        'xmlns:tiff="http://ns.adobe.com/tiff/1.0/"'
    )
    if elements:
        body = (
            ">"
            + "".join(f"<{k}>{v}</{k}>" for k, v in fields.items())
            + "</rdf:Description>"
        )
    else:
        body = " ".join([""] + [f'{k}="{v}"' for k, v in fields.items()]) + "/>"
    xml = (opening + body + "</rdf:RDF></x:xmpmeta>").encode("utf-8")
    data = b"XML:com.adobe.xmp\x00" + bytes([int(compressed), 0, 0, 0])
    return chunk(b"iTXt", data + (zlib.compress(xml) if compressed else xml))


def binary_exif_jpeg(png):
    from PIL import Image, TiffImagePlugin

    # A binary TIFF EXIF IFD, with the same physical camera parameters as
    # the PNG XMP cases. No XMP or 35 mm equivalent is needed in this control.
    exif = Image.Exif()
    exif[34665] = {
        37386: TiffImagePlugin.IFDRational(100, 1),
        40962: WIDTH,
        40963: HEIGHT,
        41486: TiffImagePlugin.IFDRational(X_NUM, X_DEN),
        41487: TiffImagePlugin.IFDRational(342000, 947),
        41488: 2,
    }
    output = io.BytesIO()
    with Image.open(io.BytesIO(png)) as image:
        image.convert("RGB").save(output, "JPEG", quality=95, exif=exif)
    return output.getvalue()


def fixtures():
    prefix, suffix = image_parts()
    resolution = f"{X_NUM}/{X_DEN}"
    metadata = {
        "no-metadata": b"",
        "decimal": xmp_packet("100", repr(X_NUM / X_DEN)),
        "rational": xmp_packet("100/1", resolution),
        "compressed-elements": xmp_packet(
            "100/1", resolution, compressed=True, elements=True
        ),
        "two-rationals": xmp_packet("125/2", resolution),
        "zero-denominator": xmp_packet("100/1", f"{X_NUM}/0"),
        "invalid-denominator": xmp_packet("100/1", f"{X_NUM}/invalid"),
        "invalid-focal": xmp_packet("100/0", resolution),
        "equivalent-precedence": xmp_packet(
            "100/1", resolution, equivalent="100"
        ),
        "explicit-precedence": xmp_packet("100/1", resolution),
    }
    result = {
        "binary-exif-jpeg": ("image.jpg", binary_exif_jpeg(prefix + suffix))
    }
    result.update(
        {
            name: ("image.png", prefix + packet + suffix)
            for name, packet in metadata.items()
        }
    )
    return result


def read_camera_details(database):
    camera = ADAPTER.read_focal_camera(database)
    require(
        (camera.width, camera.height) == (WIDTH, HEIGHT)
        and camera.params[1:] == (WIDTH / 2, HEIGHT / 2, 0.0)
        and camera.features
        and camera.features > 0,
        "Focal validation did not extract features with the original image dimensions",
    )
    return camera


def read_camera(database):
    camera = read_camera_details(database)
    return camera.params[0], camera.prior, camera.features


def focal_matches(actual, prior, expected):
    return (
        isinstance(actual, (float, int))
        and math.isfinite(actual)
        and math.isclose(actual, expected[0], rel_tol=1e-7, abs_tol=1e-4)
        and prior == expected[1]
    )


def check_report(report):
    expected = expected_cases()
    cases = report.get("cases", [])
    require(
        len(cases) == len(expected)
        and {case.get("name") for case in cases} == set(expected),
        "Incomplete focal-length acceptance",
    )
    for case in cases:
        expected_source = ADAPTER.expected_calibration_source(
            case["name"], expected[case["name"]][1]
        )
        require(
            case.get("passed") is True
            and case.get("keypoints", 0) > 0
            and focal_matches(
                case.get("focalLengthPixels"),
                case.get("priorFocalLength"),
                expected[case["name"]],
            ),
            f"Incorrect focal-length acceptance result: {case['name']}",
        )
        if expected_source is not None:
            require(
                case.get("cameraSource") == expected_source,
                f"Incorrect focal-length calibration source: {case['name']}",
            )
    require(
        report.get("passed") is True, "Focal-length validation did not pass"
    )


def verify_focal(cli, work):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=False)
    report = {"passed": False, "cases": []}
    for name, (filename, payload) in fixtures().items():
        case_dir = work / name
        images = case_dir / "图像 images"
        images.mkdir(parents=True)
        path = images / filename
        path.write_bytes(payload)
        before = sha256(path)
        database = case_dir / "focal.db"
        # Only the explicit-precedence case supplies a user calibration.
        camera_params = (
            f"900,{WIDTH / 2},{HEIGHT / 2},0"
            if name == "explicit-precedence"
            else None
        )
        args = [
            "--database_path",
            database,
            "--image_path",
            images,
            *ADAPTER.cpu_extraction_options(
                "SIMPLE_RADIAL",
                camera_params,
                max_image_size=512,
                max_num_features=512,
            ),
        ]
        cli("feature_extractor", *args)
        camera = read_camera_details(database)
        actual, prior, features = (
            camera.params[0],
            camera.prior,
            camera.features,
        )
        expected = expected_cases()[name]
        require(sha256(path) == before, f"Input image was changed: {name}")
        expected_source = ADAPTER.expected_calibration_source(name, expected[1])
        passed = focal_matches(actual, prior, expected) and (
            expected_source is None
            or camera.calibration_source == expected_source
        )
        report["cases"].append(
            {
                "name": name,
                "focalLengthPixels": actual,
                "priorFocalLength": prior,
                "expectedFocalLengthPixels": expected[0],
                "expectedPriorFocalLength": expected[1],
                "keypoints": features,
                "imageSha256": before,
                "passed": passed,
                **(
                    {
                        "cameraSource": camera.calibration_source,
                        "expectedCameraSource": expected_source,
                    }
                    if expected_source is not None
                    else {}
                ),
            }
        )
        print(
            f"{name}: focal={actual:.9f}, expected={expected[0]:.9f}, prior={prior}, {'PASS' if passed else 'FAIL'}",
            flush=True,
        )
        write_json(work / "focal-validation.json", report)
    report["passed"] = all(case["passed"] for case in report["cases"])
    write_json(work / "focal-validation.json", report)
    check_report(report)
    return report


def main():
    """Run the focal regression against a separately installed COLMAP runtime."""
    from smoke import sanitized_env

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colmap", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument(
        "--platform", required=True, choices=("windows", "linux", "macos")
    )
    options = parser.parse_args()
    executable = options.colmap.resolve(strict=True)
    work = options.work.resolve()
    env = sanitized_env(options.platform)
    calls = 0

    def cli(command, *args):
        nonlocal calls
        result = subprocess.run(
            [str(executable), command, *map(str, args)],
            env=env,
            cwd=work,
            capture_output=True,
            timeout=180,
        )
        log = work / f"{calls:02}-{command}.log"
        log.write_bytes(result.stdout + result.stderr)
        calls += 1
        require(
            result.returncode == 0,
            f"Focal validation command failed; see {log}",
        )

    verify_focal(cli, work)


if __name__ == "__main__":
    main()
