# SPDX-License-Identifier: BSD-3-Clause
"""Versioned release profiles with one resolved, portable runtime identity."""

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from compat import get_adapter

HERE = Path(__file__).resolve().parent
PLATFORMS = ("windows", "linux", "macos")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def canonical_bytes(value):
    """Stable across checkout line endings, platform and JSON key ordering."""
    return (
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def read_object(path, fields, optional=()):
    try:
        data = json.loads(
            path.read_text(encoding="utf-8-sig"),
            object_pairs_hook=unique_object,
        )
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Invalid configuration {path}: {error}") from error
    require(
        isinstance(data, dict), f"Configuration must be a JSON object: {path}"
    )
    require(
        set(fields) <= set(data) <= set(fields) | set(optional),
        f"Unexpected or missing configuration fields in {path}: {sorted(set(data) ^ set(fields))}",
    )
    if "schemaVersion" in fields:
        require(
            type(data["schemaVersion"]) is int and data["schemaVersion"] == 1,
            f"Unsupported configuration schema: {path}",
        )
    return data


def identifier(value):
    require(
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value),
        f"Invalid configuration identifier: {value!r}",
    )
    return value


def string_list(value, field):
    require(
        isinstance(value, list)
        and all(isinstance(item, str) and item for item in value),
        f"Invalid {field}",
    )
    require(len(set(value)) == len(value), f"Duplicate entries in {field}")
    return value


def hash_value(value, length, field):
    require(
        isinstance(value, str)
        and re.fullmatch(rf"[0-9a-f]{{{length}}}", value),
        f"Invalid {field}",
    )


def integer(value, minimum, field):
    require(type(value) is int and value >= minimum, f"Invalid {field}")


def named_config(directory, name, fields, optional=()):
    name = identifier(name)
    path = directory / (name + ".json")
    require(
        path.resolve().is_relative_to(directory.resolve()),
        f"Configuration file escapes its directory: {name}",
    )
    data = read_object(path, {"schemaVersion", "id", *fields}, optional)
    require(
        data["id"] == name, f"Configuration ID does not match filename: {name}"
    )
    return {k: v for k, v in data.items() if k not in ("schemaVersion", "id")}


def checked_patch_path(root, relative, checksum):
    require(
        isinstance(relative, str) and "\\" not in relative,
        "Patch path must use relative POSIX spelling",
    )
    parts = PurePosixPath(relative)
    require(
        not parts.is_absolute()
        and len(parts.parts) > 1
        and parts.parts[0] == "patches"
        and ".." not in parts.parts,
        f"Unsafe patch path: {relative}",
    )
    path = root / parts
    require(
        path.resolve().is_relative_to((root / "patches").resolve()),
        f"Patch path escapes patches/: {relative}",
    )
    hash_value(checksum, 64, "patch SHA-256")
    require(
        path.is_file() and sha256_bytes(path.read_bytes()) == checksum,
        f"Runtime patch is missing or changed: {relative}",
    )
    return path


def resolve_source_patch(root, profile_id, profile, catalog):
    # Never silently downgrade this candidate to an unpatched build, or
    # activate the source change for an existing stable or HIP profile.
    if profile_id != "4.2.1-runtime.3":
        require(
            not {"sourcePatchId", "unixSourcePatchIds"} & profile.keys(),
            "Unexpected source patch",
        )
        return {}
    patch_id = identifier(profile.get("sourcePatchId"))
    require(
        patch_id == "colmap-4.2.1-windows-vocab-index-v4",
        "The Windows candidate requires the guarded vocabulary index patch",
    )
    unix = profile.get("unixSourcePatchIds")
    require(
        unix
        == {p: f"colmap-4.2.1-{p}-vocab-index-v1" for p in ("linux", "macos")},
        "Missing or incompatible Unix vocabulary index patch",
    )
    return {
        "sourcePatch": source_edit(root, profile, catalog, "windows", patch_id),
        "unixSourcePatches": {
            p: source_edit(root, profile, catalog, p, name)
            for p, name in unix.items()
        },
    }


def source_edit(root, profile, catalog, platform, patch_id):
    patch = catalog.get(patch_id)
    filename = (
        patch_id
        if platform == "windows"
        else "colmap-4.2.1-unix-vocab-index-v1"
    )
    hashes = {
        "patchSha256",
        "beforeSha256",
        "afterSha256",
        "stagedTreeSha256",
        "versionSha256",
    }
    expected = {
        "target": "colmap/source",
        "upstreamCommit": profile["upstreamCommit"],
        "platforms": [platform],
        "patch": f"patches/{filename}.patch",
        "file": "src/colmap/retrieval/visual_index.cc",
        "requiredChecks": ["vocab-index-parity"],
    }
    require(
        isinstance(patch, dict)
        and set(patch) == set(expected) | hashes
        and all(patch[k] == v for k, v in expected.items())
        and patch["beforeSha256"] != patch["afterSha256"],
        f"Missing or incompatible COLMAP source patch: {patch_id}",
    )
    for key in hashes:
        hash_value(patch[key], 64, key)
    checked_patch_path(root, patch["patch"], patch["patchSha256"])
    return {"id": patch_id, **patch}


@dataclass(frozen=True)
class RuntimeProfile:
    root: Path
    id: str
    compatibility_adapter: str
    vcpkg_registry_baseline: str
    openimageio_port: dict
    patch_ids: tuple[str, ...]
    lock: dict

    @property
    def platforms(self):
        return tuple(self.lock.get("platforms", PLATFORMS))

    @property
    def experimental(self):
        return self.lock.get("channel") == "experimental"

    @property
    def artifact_prefix(self):
        return f"colmap-{self.id}"

    def backend(self, platform):
        require(
            platform in self.platforms,
            f"Unsupported platform for {self.id}: {platform}",
        )
        return self.lock.get(
            "gpuBackend", "cpu" if platform == "macos" else "cuda"
        )

    def snapshot(self):
        return {
            "schemaVersion": 1,
            "profileId": self.id,
            "compatibilityAdapter": self.compatibility_adapter,
            "vcpkgRegistryBaseline": self.vcpkg_registry_baseline,
            "openImageIOPort": self.openimageio_port,
            "patchIds": list(self.patch_ids),
            "lock": self.lock,
        }

    def snapshot_bytes(self):
        return canonical_bytes(self.snapshot())

    def source_patch(self, platform):
        if platform in ("linux", "macos"):
            return self.lock.get("unixSourcePatches", {}).get(platform)
        patch = self.lock.get("sourcePatch")
        return patch if patch and platform in patch["platforms"] else None

    def identity(self, platform=None):
        identity = {
            "profileId": self.id,
            "compatibilityAdapter": self.compatibility_adapter,
            "resolvedProfileSha256": sha256_bytes(self.snapshot_bytes()),
            # The legacy field now identifies the canonical *resolved* lock,
            # not the line endings or layout of a monolithic source file.
            "toolchainLockSha256": sha256_bytes(canonical_bytes(self.lock)),
        }
        if platform is not None and "sourcePatch" in self.lock:
            require(platform in self.platforms, "Invalid source patch platform")
            identity["sourceRepository"] = self.lock["upstreamRepository"]
            identity["sourcePatch"] = deepcopy(self.source_patch(platform))
        return identity

    def dependency_identity(self, platform=None):
        """Only recipe-relevant values, never the release/profile identifier."""
        identity = {
            "vcpkgRegistryBaseline": self.vcpkg_registry_baseline,
            "openImageIOPort": self.openimageio_port,
            "openImageIOPatch": self.lock["openImageIOPatch"]["vcpkg"],
        }
        if edit := self.source_patch(platform):
            if platform != "macos":
                from vocab_blas import recipe

                identity["openblas"] = recipe(platform)
            if platform != "windows":
                identity["vocabIndex"] = edit["id"]
        return identity

    def check_identity(self, record):
        if "sourcePatch" in self.lock:
            require(
                record.get("platform") in self.platforms
                and record.get("sourceCommit") == self.lock["upstreamCommit"],
                "Missing or wrong patched source identity",
            )
        else:
            require("sourcePatch" not in record, "Unexpected source patch")
        for key, expected in self.identity(record.get("platform")).items():
            require(
                key in record and record[key] == expected,
                f"Runtime profile identity mismatch: {key}",
            )

    @staticmethod
    def has_identity(record):
        # toolchainLockSha256 also existed in legacy schema-1 packages.
        return any(
            key in record
            for key in (
                "profileId",
                "compatibilityAdapter",
                "resolvedProfileSha256",
                "sourcePatch",
            )
        )

    def verify_source_registry(self, source):
        path = Path(source) / "vcpkg-configuration.json"
        try:
            config = json.loads(
                path.read_text(encoding="utf-8"),
                object_pairs_hook=unique_object,
            )
        except (OSError, ValueError) as error:
            raise RuntimeError(
                f"Cannot read upstream vcpkg configuration: {error}"
            ) from error
        registry = (
            config.get("default-registry") if isinstance(config, dict) else None
        )
        require(
            isinstance(registry, dict)
            and registry.get("kind") == "git"
            and isinstance(registry.get("repository"), str)
            and registry.get("repository", "")
            .rstrip("/")
            .removesuffix(".git")
            .casefold()
            == "https://github.com/microsoft/vcpkg"
            and registry.get("baseline") == self.vcpkg_registry_baseline,
            "Upstream vcpkg registry baseline differs from the selected runtime profile",
        )


def load_profile(root=HERE, profile_id=None):
    """Resolve an explicit profile or the branch's active profile.

    Keep the existing flat lock interface for build/packaging stages. Selection
    is by an explicit checked-in profile name. Its identity cannot be
    overridden with a mutable upstream ref or individual toolchain variables.
    """
    root = Path(root).resolve()
    config = root / "config"
    if profile_id is None:
        profile_id = read_object(
            config / "active-profile.json", {"schemaVersion", "profileId"}
        )["profileId"]
    profile_id = identifier(profile_id)
    profile = named_config(
        config / "profiles",
        profile_id,
        {
            "colmapVersion",
            "upstreamRepository",
            "upstreamCommit",
            "runtimeRevision",
            "compatibilityAdapter",
            "toolchainId",
            "resourcesId",
            "disabledFeatures",
            "macosExtraDependencies",
            "vcpkgRegistryBaseline",
            "openImageIOPort",
            "patchIds",
        },
        {
            "channel",
            "gpuBackend",
            "platforms",
            "sourcePatchId",
            "unixSourcePatchIds",
        },
    )
    version = profile["colmapVersion"]
    revision = profile["runtimeRevision"]
    integer(revision, 1, "runtime revision")
    require(
        profile["upstreamRepository"] == "https://github.com/colmap/colmap.git",
        "Unexpected COLMAP upstream repository",
    )
    hash_value(profile["upstreamCommit"], 40, "COLMAP upstream commit")
    hash_value(profile["vcpkgRegistryBaseline"], 40, "vcpkg registry baseline")
    experimental = profile.get("channel") == "experimental"
    if experimental:
        require(
            profile.get("gpuBackend") == "hip"
            and profile.get("platforms") == ["windows", "linux"]
            and profile_id
            == f"{version}-{profile['upstreamCommit'][:8]}-hip-experimental.{revision}",
            "Invalid experimental HIP profile",
        )
    else:
        require(
            not set(profile) & {"channel", "gpuBackend", "platforms"}
            and profile_id == f"{version}-runtime.{revision}",
            "Profile ID does not match its version/revision",
        )
    adapter_id = identifier(profile["compatibilityAdapter"])
    get_adapter(adapter_id, version)
    require(
        (adapter_id == "colmap_4_3_dev_hip") == experimental,
        "Compatibility adapter and GPU backend disagree",
    )

    toolchain = named_config(
        config / "toolchains",
        profile["toolchainId"],
        {
            "vcpkgCommit",
            "cmakeVersion",
            "ninjaVersion",
            "ccacheVersion",
            "architectures",
            "tools",
            *({"hip"} if experimental else {"cuda", "macosDependencies"}),
        },
    )
    hash_value(toolchain["vcpkgCommit"], 40, "vcpkg tool commit")
    resources = named_config(
        config / "resources",
        profile["resourcesId"],
        {"offlineVocabulary", "msvcRuntimeLicense"},
    )
    disabled = string_list(profile["disabledFeatures"], "disabledFeatures")
    require(
        not set(disabled)
        & {
            "CUDA_ENABLED",
            "CASPAR_ENABLED",
            "CASPAR_USE_DOUBLE",
            "HIP_ENABLED",
            "COLMAP_HASH_MAP_BACKEND",
            "CCACHE_ENABLED",
        },
        "Conflicting disabledFeatures entries",
    )
    extra = string_list(
        profile["macosExtraDependencies"], "macosExtraDependencies"
    )
    if experimental:
        require(not extra, "HIP profile must not contain macOS dependencies")
        validate_hip_lock(toolchain)
    else:
        mac = toolchain["macosDependencies"]
        require(
            isinstance(mac, dict)
            and set(mac) == {"deploymentTarget", "libomp"},
            "Invalid macOS toolchain dependencies",
        )

    port = profile["openImageIOPort"]
    require(
        isinstance(port, dict)
        and set(port)
        == {
            "version",
            "upstreamCommit",
            "basePortTree",
            "basePortVersion",
            "sourceSha512",
        },
        "Missing or invalid locked OpenImageIO base port",
    )
    require(
        isinstance(port["version"], str) and port["version"],
        "Invalid OpenImageIO version",
    )
    hash_value(port["upstreamCommit"], 40, "OpenImageIO upstream commit")
    hash_value(port["basePortTree"], 40, "OpenImageIO port tree")
    hash_value(port["sourceSha512"], 128, "OpenImageIO source SHA-512")
    integer(port["basePortVersion"], 0, "OpenImageIO base port-version")

    catalog = read_object(
        root / "patches/series.json", {"schemaVersion", "patches"}
    )["patches"]
    require(isinstance(catalog, dict), "Invalid dependency patch catalog")
    patch_ids = string_list(profile["patchIds"], "patchIds")
    require(
        len(patch_ids) <= 1,
        "Multiple repairs for the same OpenImageIO port are not supported",
    )
    selected = None
    for patch_id in patch_ids:
        identifier(patch_id)
        entry = catalog.get(patch_id)
        require(
            isinstance(entry, dict), f"Unknown dependency patch: {patch_id}"
        )
        require(
            set(entry)
            == {
                "target",
                "vcpkgCommit",
                "version",
                "basePortTree",
                "basePortVersion",
                "portVersion",
                "patch",
                "patchSha256",
                "platforms",
                "requiredChecks",
                "issue",
                "retireWhen",
            },
            f"Invalid dependency patch entry: {patch_id}",
        )
        require(
            entry["target"] == "vcpkg/openimageio"
            and entry["vcpkgCommit"] == toolchain["vcpkgCommit"]
            and all(
                entry[k] == port[k]
                for k in ("version", "basePortTree", "basePortVersion")
            )
            and set(string_list(entry["platforms"], "patch platforms"))
            == set(profile.get("platforms", PLATFORMS))
            and string_list(entry["requiredChecks"], "patch requiredChecks")
            == ["xmp-rational-focal-length"],
            f"Patch is incompatible with the selected OpenImageIO port: {patch_id}",
        )
        integer(
            entry["portVersion"],
            port["basePortVersion"] + 1,
            "patched OpenImageIO port-version",
        )
        checked_patch_path(root, entry["patch"], entry["patchSha256"])
        selected = {
            **port,
            **{
                key: entry[key]
                for key in ("portVersion", "patch", "patchSha256")
            },
        }

    lock = {
        "schemaVersion": 1,
        **{
            k: profile[k]
            for k in (
                "colmapVersion",
                "upstreamRepository",
                "upstreamCommit",
                "runtimeRevision",
            )
        },
        "openImageIOPatch": {"vcpkg": selected},
        **resolve_source_patch(root, profile_id, profile, catalog),
        **toolchain,
        **(
            {k: profile[k] for k in ("channel", "gpuBackend", "platforms")}
            if experimental
            else {"macosDependencies": {**mac, "extraDependencies": extra}}
        ),
        **resources,
        "disabledFeatures": disabled,
    }
    return RuntimeProfile(
        root,
        profile_id,
        adapter_id,
        profile["vcpkgRegistryBaseline"],
        port,
        tuple(patch_ids),
        lock,
    )


def validate_hip_lock(toolchain):
    hip = toolchain["hip"]
    require(
        isinstance(hip, dict)
        and set(hip)
        == {
            "release",
            "components",
            "manager",
            "wheels",
            "licenses",
            "identities",
            "sysdeps",
            "windowsOpenMP",
            "runtimeSupportFiles",
        },
        "Invalid HIP SDK lock",
    )
    arches = string_list(toolchain["architectures"], "HIP architectures")
    omp = hip["windowsOpenMP"]
    require(
        set(omp) == {"version", "openmp", "cmake"},
        "Invalid source-built Windows OpenMP lock",
    )
    for component in ("openmp", "cmake"):
        entry = omp[component]
        require(
            entry["url"]
            == f"https://github.com/llvm/llvm-project/releases/download/llvmorg-{omp['version']}/{component}-{omp['version']}.src.tar.xz",
            "Unexpected Windows OpenMP source",
        )
        hash_value(entry["sha256"], 64, "Windows OpenMP SHA-256")
    require(
        bool(arches)
        and all(re.fullmatch(r"gfx[0-9a-f]+", arch) for arch in arches),
        "Invalid HIP architecture",
    )
    require(
        re.fullmatch(r"\d+\.\d+\.\d+", hip["release"])
        and set(hip["components"]) == {"hip", "hiprand", "rocrand", "llvm"}
        and all(
            re.fullmatch(r"\d+\.\d+\.\d+", v)
            for v in hip["components"].values()
        ),
        "Invalid HIP component version",
    )
    require(
        set(toolchain["tools"]) == {"windows", "linux"}
        and set(hip["wheels"])
        == set(hip["identities"])
        == {"windows", "linux"},
        "HIP SDK must have two platform locks",
    )
    require(
        set(hip["runtimeSupportFiles"]) == {"windows", "linux"},
        "Missing ROCm runtime support files",
    )
    for platform, entries in hip["runtimeSupportFiles"].items():
        expected = {
            "windows": (
                "_rocm_sdk_core/bin/AMD.ROCM.Comgr.MANIFEST",
                "bin/AMD.ROCM.Comgr.MANIFEST",
                "comgr",
            ),
            "linux": (
                "_rocm_sdk_core/lib/rocm_sysdeps/share/libdrm/amdgpu.ids",
                "lib/rocm_sysdeps/share/libdrm/amdgpu.ids",
                "libdrm",
            ),
        }[platform]
        require(
            len(entries) == 1
            and tuple(
                entries[0][k]
                for k in ("sourcePath", "archivePath", "component")
            )
            == expected,
            "Missing or unsafe ROCm runtime support path",
        )
        hash_value(
            entries[0]["sha256"], 64, "ROCm runtime support file SHA-256"
        )
        integer(entries[0]["bytes"], 1, "ROCm runtime support file size")
    index = "https://stable.repo.amd.com/rocm/core/whl-next/"
    validate_hip_download(
        hip["manager"], index + f"rocm/rocm-{hip['release']}.tar.gz"
    )
    for platform, wheels in hip["wheels"].items():
        require(
            set(wheels)
            == {"core", "devel", "libraries", *(f"device-{a}" for a in arches)},
            "Incomplete or mixed HIP SDK wheel set",
        )
        tag = "win_amd64" if platform == "windows" else "linux_x86_64"
        for component, entry in wheels.items():
            package = "rocm-sdk-" + component
            filename = f"{package.replace('-', '_')}-{hip['release']}-py3-none-{tag}.whl"
            validate_hip_download(entry, index + package + "/" + filename)
            if component.startswith("device-"):
                files = entry.get("deviceFiles", [])
                arch = component.removeprefix("device-")
                require(
                    files
                    and any(
                        f["path"]
                        == f"_rocm_sdk_libraries/.kpack/rand_lib_{arch}.kpack"
                        for f in files
                    ),
                    f"Missing rocRAND device data for {arch}",
                )
                for file in files:
                    require(
                        re.fullmatch(
                            r"_rocm_sdk_(?:core|libraries)/\.kpack/[a-zA-Z0-9_.-]+\.kpack",
                            file["path"],
                        ),
                        "Unsafe ROCm device file path",
                    )
                    hash_value(file["sha256"], 64, "ROCm device file SHA-256")
                    integer(file["bytes"], 1, "ROCm device file size")
    require(
        isinstance(hip["licenses"], dict) and hip["licenses"],
        "Missing ROCm license lock",
    )
    for entry in hip["licenses"].values():
        require(
            entry["url"].startswith("https://raw.githubusercontent.com/ROCm/"),
            "ROCm license must come from the official component source",
        )
        hash_value(entry["sha256"], 64, "ROCm license SHA-256")
        integer(entry["bytes"], 1, "ROCm license size")
    for identity in hip["identities"].values():
        require(
            set(identity)
            == {"theRockCommit", "sourceCommits", "hipVersion", "hipGitHash"},
            "Invalid HIP SDK identity",
        )
        hash_value(identity["theRockCommit"], 40, "TheRock commit")
        require(
            set(identity["sourceCommits"])
            == {"rocm-systems", "rocm-libraries", "llvm-project"},
            "Missing ROCm source pins",
        )
        for commit in identity["sourceCommits"].values():
            hash_value(commit, 40, "ROCm source commit")
        require(
            re.fullmatch(r"\d+\.\d+\.\d+", identity["hipVersion"])
            and re.fullmatch(r"[0-9a-f]{7,40}", identity["hipGitHash"]),
            "Invalid HIP header identity",
        )
    require(
        set(hip["sysdeps"])
        == {
            "zlib",
            "zstd",
            "elfutils",
            "libdrm",
            "numactl",
            "bzip2",
            "liblzma",
        },
        "Missing Linux ROCm private dependency license",
    )
    for entry in hip["sysdeps"].values():
        require(
            entry["url"].startswith(
                "https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/"
            )
            and entry["recipe"].startswith(
                "https://github.com/ROCm/TheRock/tree/"
            ),
            "Unexpected ROCm private dependency source",
        )
        hash_value(entry["sha256"], 64, "ROCm private dependency SHA-256")
        integer(entry["bytes"], 1, "ROCm private dependency size")
        files = string_list(entry["licenseFiles"], "private dependency notices")
        require(
            files
            and all(
                not PurePosixPath(f).is_absolute()
                and ".." not in PurePosixPath(f).parts
                and "\\" not in f
                for f in files
            ),
            "Unsafe private dependency notices",
        )


def validate_hip_download(entry, url):
    require(entry.get("url") == url, "Unexpected official ROCm download")
    hash_value(entry.get("sha256"), 64, "ROCm archive SHA-256")
    integer(entry.get("bytes"), 1, "ROCm archive size")


def build_matrix(profile, selection):
    require(
        selection == "all" or selection in profile.platforms,
        f"Platform {selection} is unavailable in {profile.id}",
    )
    runners = {
        "windows": "windows-2022",
        "linux": "ubuntu-22.04",
        "macos": "macos-15",
    }
    return {
        "include": [
            {"platform": p, "runner": runners[p]}
            for p in profile.platforms
            if selection in ("all", p)
        ]
    }
