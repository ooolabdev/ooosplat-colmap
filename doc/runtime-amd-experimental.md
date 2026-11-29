<!-- SPDX-License-Identifier: BSD-3-Clause -->
# AMD GPU / HIP 实验版

本配置独立于默认 `4.2.1-runtime.2`。同在 `main`，构建时仍检出独立、锁定的官方源码；不以 fork HEAD 代替 COLMAP 源码，不修改 OOOSplat 或 COLMAP 算法源码。

| 项目 | 实验配置 |
|---|---|
| Profile / 预发行版本 | `4.3.0.dev0-66c958b2-hip-experimental.1` |
| COLMAP 官方开发提交 | [66c958b28c1dd512a7f09b2ab0ffbc9074100e6d](https://github.com/colmap/colmap/commit/66c958b28c1dd512a7f09b2ab0ffbc9074100e6d) |
| 平台 | Windows x64、Linux x64（`all` 仅这两种）；macOS 继续用稳定配置 |
| SDK | ROCm 10.1.0，HIP 发布标识 7.16.0、实际头文件 7.16.26385；hipRAND 3.4.0、rocRAND 5.0.0、AMD Clang 24.0.0 |
| vcpkg | `c748cb44f2a435fcf015c35225c9d5545fe0021c` |
| 编译工具 | CMake 4.3.2、Ninja 1.12.1、ccache 4.13.6 |
| 加速范围 | GPU SIFT 特征提取及匹配；Ceres BA 仍使用 CPU，不含 CUDA/Caspar、MVS、GUI 或 ONNX |

编译全部锁定的 AMD GPU target：`gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201`。这些是编译目标，不表示每个 GPU 或驱动均通过实机验证。Intel GPU 不属于 AMD HIP 后端。

SDK 使用 AMD 官方 [TheRock wheel 仓库](https://stable.repo.amd.com/rocm/core/whl-next/)。锁文件记录实际归档 SHA-256、TheRock/ROCm 源码提交、组件与设备代码身份。Windows 用同一 AMD Clang GNU frontend 编译 C、C++ 和 HIP（x64 MSVC ABI），保留 VS2022 v143 和 Windows SDK 构建 vcpkg 依赖；预检将 MSVC `/MD` 生成的 C++ 对象与 HIP 程序实际链接。CMake 原生 HIP 不允许 Windows 工程把 MSVC 与 Clang 混合用作语言编译器。Windows 实验版关闭 IPO 避免原生 HIP/Clang 的 LTO 兼容问题，保持正常 Release 优化；不影响稳定版。Windows OpenMP 使用锁定 LLVM 20.1.8 源码构建的运行库，不分发 VS `debug_nonredist` 中的 LLVM OpenMP DLL。Linux host 仍用 GCC/G++ 12，HIP 使用 AMD Clang。

Windows 实验配置针对官方锁定 PoseLib CMake 目标移除仅 Unix 目标需要的 `-fPIC`（Windows MSVC ABI 的 Clang 明确不支持该开关），并通过 PoseLib 原有 `WERROR=OFF` 保留警告但不将其升为错误。构建脚本在生成的真实编译命令中验证这一调整；COLMAP 和 PoseLib 算法源码、依赖源码 SHA 均不改变。

FAISS 1.15.1 的 Windows DD 目标原本使用 CL 风格 `/arch` 参数。实验配置保留官方动态分派的 AVX2、AVX512、VPOPCNT 和 SPR 四组，采用该版本官方 GNU/Clang 等价参数，逐个审计实际 SIMD 源文件的编译命令。普通 CPU 代码使用 FAISS GNU DD 的 SSE4/POPCNT 基线，AVX/AVX2 仅在对应分派文件中开启；不禁用离线闭环或降低 SIMD 能力。

该版本 FAISS 的三个内部模板声明与定义的指针顶层 `const` 修饰也存在差异，AMD Clang 的 Windows MSVC ABI 因此生成不同的链接符号。只在构建目录生成声明兼容头（14 处 `* __restrict` 对齐为定义已有的 `* const __restrict`），并锁定原始头和生成头的 SHA-256；仅两个相关翻译单元优先包含它。校验实际包含路径以及编译目标文件的未定义、已定义模板符号完全对应。没有修改 FAISS 原始源码、函数实现或 COLMAP 算法；今后升级该依赖时应重新审核并在上游修复后移除此处理。

Linux 主机代码链接 GCC 12 的 GNU OpenMP (`libgomp`)；构建与收集时明确优先使用该实际 GNU 运行库，防止 ROCm SDK 中同名 LLVM `libomp` 别名覆盖它。包中记录 Ubuntu `libgomp1` 的许可证、版本和实际来源。

## 驱动与平台条件

- Windows 依据 [AMD ROCm 10.1 发布说明与支持范围](https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html)，目标为 Windows 11 25H2、相应 AMD GPU 驱动 26.10.41.05 或符合该版本兼容要求的驱动。依据 [AMD Windows 应用部署指引](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-7.2/conceptual/deployment-guidelines.html)，驱动提供 `amdhip64_7.dll`，不随应用重复分发，因此 **Windows HIP 包即使选择 CPU SIFT 也需要可加载的兼容 HIP 驱动运行时**。没有该运行时请使用稳定包的 CPU 模式。无需安装完整 HIP SDK。
- Linux 用户态库随包分发，外部 GPU 驱动、`/dev/kfd` 和 `/dev/dri/renderD*` 的访问及 GPU 型号需满足 [AMD ROCm 兼容性矩阵](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)。目标 glibc 2.35 / Ubuntu 22.04；具体 GPU 与 HWE kernel 组合按 AMD 10.1 的支持矩阵。编译目标不等于驱动支持承诺。
- GitHub hosted runner 不提供 AMD GPU 实机执行。Windows CPU 验收使用与锁定 SDK 对应的外置测试 HIP DLL，在归档之外且隔离开发 SDK；Linux 在无 GPU 干净 Ubuntu 容器中验证。两者都不能证明真实 HIP SIFT 的速度、稳定性或模型质量。GPU 验收状态保持“未验证”。
- Linux 验收容器的准备阶段在官方 Ubuntu Azure 镜像和公共镜像之间有限回退，并保留 APT 签名检查；容器的实际运行验收仍禁用网络。镜像不可用时构建失败，不跳过验收。

## 构建、验收与独立发布

在 [COLMAP runtime build](https://github.com/ooolabdev/ooosplat-colmap/actions/workflows/runtime-build.yml) 的 **Run workflow** 选择 `main`、`profile=4.3.0.dev0-66c958b2-hip-experimental.1`、`platform=all`。普通 push 不运行完整构建。Windows/Linux 各自独立执行，短目录默认 `D:/h`、`/tmp/h`，缓存与稳定 CUDA 配置隔离。GPU-less 预检实际编译并链接全部 AMD 目标；之后审计真实 COLMAP HIP 编译命令、编译器与架构，在实际 `ProgramCU.cu` 对象及安装的可执行文件中读取非空设备代码索引。未命中 GPU 编译缓存时使用经过验证的原生编译，仍记录 host 编译缓存命中和全部统计。

运行包通过完整 CPU、焦距 XMP、JPEG/PNG、中文空格路径、独立 alpha 蒙版、离线词汇树闭环、稀疏重建及 CPU Ceres 的 stage 和重新解压验收才上传。Windows 为 ZIP，Linux 为 tar.xz，布局与 [稳定包](runtime-distribution.md) 一致，额外保留根目录隐藏的 `.kpack/`（锁定各架构 rocRAND device archive）、Windows AMD COMGR 动态加载清单及 Linux ASIC 数据。请整体移动归档解压目录，包含隐藏 `.kpack/`、`bin`、`lib` 与 `licenses/`。许可证、组件来源、归档 SHA-256 及真实构建元数据见相邻清单。

首次运行可从成功 Actions 的 Artifact 下载。公开预发行版必须另行手动运行 [COLMAP runtime release](https://github.com/ooolabdev/ooosplat-colmap/actions/workflows/runtime-release.yml)，选上述 profile、同一次双平台成功运行编号、attempt，修订号留空或 `1`，默认 `publish=false` 仅校验。明确选择 `publish=true` 后，才创建 `colmap-4.3.0.dev0-66c958b2-hip-experimental.1` 的 pre-release；不会是 Latest，不覆盖任何已有标签或资产，也不重新编译。未发布之前不存在公开下载链接。

在拥有兼容 AMD GPU 和驱动的设备验证：

```sh
./colmap-runtime/bin/colmap -h
./colmap-runtime/bin/colmap feature_extractor --database_path scene.db --image_path images --FeatureExtraction.use_gpu 1 --FeatureExtraction.gpu_index 0
./colmap-runtime/bin/colmap exhaustive_matcher --database_path scene.db --FeatureMatching.use_gpu 1 --FeatureMatching.gpu_index 0
```

Windows 将入口改为 `colmap-runtime\bin\colmap.exe`，命令参数相同。`-h` 的 `with HIP` 仅表示编译能力；检查实际 GPU 执行日志中的 `Creating SIFT GPU feature extractor` / `Creating SIFT GPU feature matcher`，不能把 CPU 回退当 GPU 成功。需要本地实机回归时，在本仓库根目录使用 Python 3.12（`Pillow==11.3.0`、`psutil==7.0.0` 仅供测试脚本使用）：

```sh
python scripts/runtime/hip_smoke.py --package <解压目录> --work <新的验收目录> --gpu-index 0
```

脚本检查真实 HIP 设备、提取和匹配日志、蒙版及稀疏重建，写出独立的 `hip-gpu-acceptance.json`。不修改或重新标注已分发的归档。对于不同 GPU 型号、驱动和代表性透明素材，仍应单独测质量及效率。

## 从源码复现与 OOOSplat 接入

检出分发清单中的 **构建脚本提交**，使用相同 runner/toolchain。先把 `COLMAP_RUNTIME_PROFILE` 设为上述实验 ID（PowerShell：`$env:COLMAP_RUNTIME_PROFILE = '4.3.0.dev0-66c958b2-hip-experimental.1'`；bash：`export COLMAP_RUNTIME_PROFILE=4.3.0.dev0-66c958b2-hip-experimental.1`），然后按 [运行包分阶段命令](runtime-distribution.md) 执行 `prepare`、`preflight`、`dependencies`、`configure`、`compile`、`collect`、`verify`、`package`，使用新的短目录。SDK 及依赖由锁文件获取，不需要手动安装全套 ROCm SDK。

保留 [OpenImageIO 焦距修复](runtime-focal-fix.md)、透明图像独立蒙版约定、[离线闭环词汇树和原有接入目录](runtime-ooosplat.md)。本 4.3 开发提交的 SQLite `cameras` 表已经使用 `(camera_id, source)` 联合主键和 `CameraSource`，不再有 4.2 的 `prior_focal_length` 列。焦距回归仍校验原来的数值，并精确验证初始标定来源 `USER`、`GUESS`、`EXIF`；任何直接读取 SQLite 相机表的下游程序也应先核对新模式。现阶段 OOOSplat 正式版仍按其原有 CUDA/CPU 能力探测；采用 HIP 实验版时需独立识别 `with HIP` 和 AMD 驱动可用性，确保实际使用 GPU SIFT，而 BA 选择 Ceres CPU。不修改 OOOSplat 正式清单、训练后端或命令；该包并不实现其他项目的 AMD 训练能力。
