# SPDX-License-Identifier: BSD-3-Clause
"""Offline regression gates for the OpenImageIO dependency repair."""

import copy
import io
import sqlite3
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bundle import runtime_type, shared_runtime
from common import LOCK, compatible_key, read_json, sha256, write_json
from focal_smoke import check_report, expected_cases, fixtures, read_camera
from macos_dependencies import (
    check_macos_link_commands,
    macos_triplet,
    manifest_for_macos,
)
from oiio_patch import (
    check_configuration,
    check_link_commands,
    check_provenance,
    create_overlay,
    installed_port,
    patch_file,
    patch_identity,
)


class OpenImageIOPatchTests(unittest.TestCase):
    def test_locked_patch_and_cache_identity(self):
        identities = [
            patch_identity(platform)
            for platform in ("linux", "windows", "macos")
        ]
        self.assertEqual(identities[0], identities[1])
        self.assertEqual(identities[0], identities[2])
        self.assertEqual(
            sha256(patch_file("windows")), identities[0]["patchSha256"]
        )
        a = compatible_key(
            "linux",
            {"compiler": "gcc-12"},
            {"oiio": identities[0]["patchSha256"]},
            "x64-linux",
        )
        b = compatible_key(
            "linux", {"compiler": "gcc-12"}, {"oiio": "unpatched"}, "x64-linux"
        )
        self.assertNotEqual(a, b)
        with patch.dict(
            LOCK["openImageIOPatch"]["vcpkg"], patchSha256="0" * 64
        ):
            with self.assertRaisesRegex(
                RuntimeError, "patch is missing or changed"
            ):
                patch_file("windows")

    def test_overlay_preserves_base_recipe_and_features(self):
        identity = patch_identity("linux")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            port = root / "base"
            port.mkdir()
            recipe = (
                "set(PATCHES\n    existing.patch\n)\n"
                "vcpkg_from_github(\n"
                f"    SHA512 {identity['sourceSha512']}\n"
                "    PATCHES ${PATCHES}\n)\n"
            )
            (port / "portfile.cmake").write_text(recipe, encoding="utf-8")
            (port / "existing.patch").write_text("existing", encoding="utf-8")
            manifest = {
                "name": "openimageio",
                "version": identity["version"],
                "port-version": identity["basePortVersion"],
                "dependencies": ["libpng", "libjpeg-turbo"],
            }
            write_json(port / "vcpkg.json", manifest)
            overlay = create_overlay(port, root / "overlays") / "openimageio"
            self.assertEqual(read_json(port / "vcpkg.json"), manifest)
            self.assertEqual(
                read_json(overlay / "vcpkg.json"),
                {**manifest, "port-version": identity["portVersion"]},
            )
            self.assertEqual((port / "portfile.cmake").read_text(), recipe)
            patch_name = patch_file("linux").name
            self.assertEqual(
                (overlay / "portfile.cmake").read_text(),
                recipe.replace(
                    "set(PATCHES\n", f"set(PATCHES\n    {patch_name}\n"
                ),
            )
            self.assertEqual(
                sha256(overlay / patch_name), identity["patchSha256"]
            )
            self.assertEqual(
                (overlay / "existing.patch").read_text(), "existing"
            )

            with self.assertRaisesRegex(RuntimeError, "fresh"):
                create_overlay(port, root / "overlays")
            write_json(port / "vcpkg.json", {**manifest, "version": "wrong"})
            with self.assertRaisesRegex(
                RuntimeError, "base OpenImageIO port version"
            ):
                create_overlay(port, root / "wrong-version")
            write_json(port / "vcpkg.json", manifest)
            (port / "portfile.cmake").write_text(
                recipe.replace(identity["sourceSha512"], "wrong"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "port recipe"):
                create_overlay(port, root / "wrong-recipe")

    def test_installed_port_rejects_unpatched_or_mixed_dependency(self):
        identity = patch_identity("windows")
        record = f"Package: openimageio\nVersion: {identity['version']}\nPort-Version: {identity['portVersion']}\nArchitecture: x64-windows-release\nAbi: abc\nStatus: install ok installed\n"
        self.assertEqual(
            installed_port(record, "x64-windows-release")["portVersion"],
            identity["portVersion"],
        )
        self.assertEqual(
            installed_port(record.replace("\n", "\r\n"), "x64-windows-release")[
                "version"
            ],
            identity["version"],
        )
        for bad in (
            record.replace("Port-Version: 2", "Port-Version: 1"),
            record.replace("Port-Version: 2\n", ""),
            record.replace(identity["version"], "3.2.2.0"),
            record.replace("Abi: abc\n", ""),
            record + "\n" + record,
        ):
            with self.assertRaises(RuntimeError):
                installed_port(bad, "x64-windows-release")
        with self.assertRaises(RuntimeError):
            installed_port(record, "arm64-osx")

    def test_actual_link_must_use_selected_port(self):
        prefix = "D:/c/i/x64-windows-release"
        check_configuration(
            {"OpenImageIO_DIR": prefix + "/share/openimageio"},
            prefix + "/share/openimageio",
            "windows",
        )
        with self.assertRaisesRegex(RuntimeError, "unpatched OpenImageIO"):
            check_configuration(
                {"OpenImageIO_DIR": "D:/other"},
                prefix + "/share/openimageio",
                "windows",
            )
        self.assertEqual(
            len(
                check_link_commands(
                    f'link "{prefix}/lib/OpenImageIO.lib" {prefix}/lib/OpenImageIO_Util.lib',
                    prefix,
                    "windows",
                )
            ),
            2,
        )
        for command in (
            "link other.lib",
            f"link {prefix}/lib/OpenImageIO.lib D:/old/OpenImageIO_Util.lib",
            f"link {prefix}-old/lib/OpenImageIO.lib",
        ):
            with self.assertRaises(RuntimeError):
                check_link_commands(command, prefix, "windows")
        for platform, base, name in (
            ("linux", "/tmp/c/i/x64-linux", "libOpenImageIO.a"),
            ("macos", "/tmp/c/i/arm64-osx", "libOpenImageIO.3.1.dylib"),
        ):
            self.assertEqual(
                len(
                    check_link_commands(
                        f"clang {base}/lib/{name}", base, platform
                    )
                ),
                1,
            )
            with self.assertRaises(RuntimeError):
                check_link_commands(
                    f"clang /opt/homebrew/lib/{name}", base, platform
                )

    def test_patch_provenance_is_mandatory(self):
        for platform in ("windows", "linux", "macos"):
            info = {"openImageIOPatch": patch_identity(platform)}
            check_provenance(info, platform)
            info["openImageIOPatch"]["patchSha256"] = "0" * 64
            with self.assertRaises(RuntimeError):
                check_provenance(info, platform)


class FocalAcceptanceTests(unittest.TestCase):
    def report(self):
        # Metadata-only gate fixture; run focal_smoke.py against an installed
        # executable to exercise the actual decoder and camera initialization.
        return {
            "passed": True,
            "cases": [
                {
                    "name": name,
                    "focalLengthPixels": focal,
                    "priorFocalLength": prior,
                    "keypoints": 32,
                    "passed": True,
                }
                for name, (focal, prior) in expected_cases().items()
            ],
        }

    def test_report_rejects_numerator_only_and_bad_metadata(self):
        report = self.report()
        check_report(report)
        for key, value in (
            ("focalLengthPixels", 2015748.031496063),
            ("focalLengthPixels", float("nan")),
            ("priorFocalLength", 0),
            ("keypoints", 0),
            ("passed", False),
        ):
            altered = copy.deepcopy(report)
            next(c for c in altered["cases"] if c["name"] == "rational")[
                key
            ] = value
            with self.assertRaisesRegex(RuntimeError, "Incorrect focal-length"):
                check_report(altered)
        report["cases"].pop()
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            check_report(report)

    def test_images_have_identical_png_pixels_and_binary_jpeg_exif(self):
        from PIL import Image

        images = fixtures()
        self.assertEqual(set(images), set(expected_cases()))
        png_bytes = set()
        for filename, payload in images.values():
            with Image.open(io.BytesIO(payload)) as image:
                if filename.endswith(".png"):
                    self.assertEqual(image.mode, "RGBA")
                    png_bytes.add(image.tobytes())
                else:
                    exif = image.getexif().get_ifd(34665)
                    self.assertEqual(float(exif[37386]), 100.0)
                    self.assertEqual(exif[41486].numerator, 512000)
                    self.assertEqual(exif[41486].denominator, 1419)
        self.assertEqual(len(png_bytes), 1)

    def test_focal_camera_reader_requires_features_and_original_dimensions(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera.db"
            db = sqlite3.connect(path)
            try:
                db.execute(
                    "CREATE TABLE cameras (model INTEGER,width INTEGER,height INTEGER,params BLOB,prior_focal_length INTEGER)"
                )
                db.execute("CREATE TABLE keypoints (rows INTEGER)")
                db.execute(
                    "INSERT INTO cameras VALUES (2,512,342,?,1)",
                    (struct.pack("<4d", 1420.0, 256, 171, 0),),
                )
                db.execute("INSERT INTO keypoints VALUES (42)")
                db.commit()
                self.assertEqual(read_camera(path), (1420.0, 1, 42))
                db.execute("UPDATE cameras SET width=256")
                db.commit()
                with self.assertRaises(RuntimeError):
                    read_camera(path)
            finally:
                db.close()


class MacOSDeploymentTests(unittest.TestCase):
    def test_macos_link_rejects_newer_host_runtime(self):
        good = "clang++ -mmacosx-version-min=14.0 /tmp/c/i/lib/libOpenImageIO.a /tmp/c/omp/lib/libomp.dylib"
        check_macos_link_commands(good, "/opt/homebrew")
        for command in (
            good.replace("14.0", "15.0"),
            good + " /opt/homebrew/opt/foo/lib/libfoo.a",
            good + " /opt/homebrew/lib/libfoo.dylib",
        ):
            with self.assertRaises(RuntimeError):
                check_macos_link_commands(command, "/opt/homebrew")

    def test_manifest_adds_required_glew_without_editing_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            (source / "cmake/vcpkg/ports").mkdir(parents=True)
            manifest = {
                "name": "colmap",
                "dependencies": ["openimageio", "ceres"],
            }
            config = {"overlay-ports": ["cmake/vcpkg/ports"]}
            write_json(source / "vcpkg.json", manifest)
            write_json(source / "vcpkg-configuration.json", config)
            target = manifest_for_macos(source, root / "manifest")
            self.assertEqual(read_json(source / "vcpkg.json"), manifest)
            self.assertEqual(
                read_json(target / "vcpkg.json")["dependencies"],
                manifest["dependencies"] + ["glew"],
            )
            self.assertEqual(
                read_json(target / "vcpkg-configuration.json"), config
            )
            self.assertIn(
                'set(VCPKG_OSX_DEPLOYMENT_TARGET "14.0")',
                macos_triplet("original"),
            )
            self.assertIn(
                "set(VCPKG_BUILD_TYPE release)", macos_triplet("original")
            )

    def test_macho_library_and_plugin_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "macho"
            for kind, expected in ((2, False), (6, True), (8, True)):
                data = bytearray(64)
                data[:4] = b"\xcf\xfa\xed\xfe"
                struct.pack_into("<I", data, 12, kind)
                path.write_bytes(data)
                self.assertEqual(runtime_type(path), "macho")
                self.assertIs(shared_runtime(path, "macho"), expected)


if __name__ == "__main__":
    unittest.main()
