<!-- SPDX-License-Identifier: BSD-3-Clause -->
# PNG / XMP 像素焦距修复（runtime.2）

## 根因及修复边界

[OOOSplat #73](https://github.com/ooolabdev/ooosplat/issues/73) 的 JPEG 和 PNG
包含相同的相机标定信息。PNG 使用 XMP 分数表达焦距/焦平面分辨率；OpenImageIO
3.1.14.0 的 `xmp.cpp::add_attrib()` 已将已知 EXIF RATIONAL/SRATIONAL
标记为 FLOAT + Rational，但旧实现的 `Strutil::stof` 只读取分子。COLMAP
收到错误的像素/英寸值后，按正常公式换算出远超真实值的像素焦距。
原 JPEG 的二进制 EXIF 分数不经过这个错误路径。

例如原始 8192×5464 文件的 `FocalLength=100/1` mm、
`FocalPlaneXResolution=8192000/1419` px/in，分辨率单位为英寸。修复前：

| 输入 | 现有 runtime.1 实测像素焦距 | 正确期望值 |
|---|---:|---:|
| JPEG（原始 EXIF） | 22,728.6598 | 22,728.6598 |
| PNG（原始 XMP） | 32,251,968.5039 | 22,728.6598 |

补丁只改变 OpenImageIO 中已标记 Rational 的浮点元数据解析：完整读取整数分子和
分母，使用 double 求比值，再转成原有 float 类型；仍接受完整合法的十进制表达。
零分母、缺失字段、无效数字、非有限值不生成错误先验，也不覆盖已取得的有效 EXIF。
不根据像素焦距大小进行任意截断，不修改图像 RGB、alpha、蒙版、相机模型或 BA 算法。
COLMAP 的 35 mm 等效焦距与显式标定优先级保持不变。

来源：

- [OpenImageIO v3.1.14.0](https://github.com/AcademySoftwareFoundation/OpenImageIO/blob/cfff4af80854f9fa4035929d64308cd253700bc1/src/libOpenImageIO/xmp.cpp)
- [COLMAP 4.2.1 焦距换算](https://github.com/colmap/colmap/blob/bd1fcf654d2dd8fefa1466999c190a246f83f4b9/src/colmap/sensor/bitmap.cc#L241)
- [锁定 vcpkg port](https://github.com/microsoft/vcpkg/tree/127402f1c75bb3d5ff6bce04b285faa4930a5aca/ports/openimageio)

## 构建与发布要求

三平台的 COLMAP 仍编译锁定的上游提交 `bd1fcf654d2dd8fefa1466999c190a246f83f4b9`。
`scripts/runtime/patches/openimageio-3.1.14.0-xmp-rational.patch` 在独立依赖目录中
通过 vcpkg overlay 应用，原 port-version 1 增为 2，保留原有 port 的补丁、版本、
依赖和配置。上游 COLMAP 源码、Caspar、CUDA 13.2.0、Ceres CPU 和离线词汇树保持不变。

发布配置通过补丁目录的 `series.json` 选择此修复；以后若上游 port 已修复该问题，
使用新发布配置锁定无补丁的 port，仍运行同一焦距回归。见 [版本维护指南](runtime-maintenance.md)。

锁定 OIIO upstream commit、原 port tree、源码哈希及本补丁 SHA-256。预检将补丁和
依赖配方纳入缓存键；依赖安装后核对 port 版本与 ABI，配置后核对 `OpenImageIO_DIR`
及 Ninja 实际链接的库路径。`BUILD-INFO.json` 和 `BUNDLED-COMPONENTS.json` 写入
补丁身份。Windows/Linux 不使用旧未修正 port；Linux 静态 OpenImageIO 同样检查链接路径。

由于 GitHub 停用 macOS 14 hosted runner，为保留原部署目标，本次准备的方案在
macOS 15 arm64 runner 上构建 `arm64-osx` 运行依赖和源码锁定的 OpenMP，Homebrew
提供构建工具。该依赖迁移不能替代真实 macOS 构建及运行检查，实际最低系统仍需核对。
不为此放宽 Mach-O 的 macOS 14.0 部署目标检查。

## 焦距验收

`scripts/runtime/focal_smoke.py` 生成相同 RGBA 像素、不同 XMP 表达的 PNG，以及
包含等价二进制 EXIF 的 JPEG。每个用例创建独立的新 SQLite 数据库并使用真实
COLMAP CPU `feature_extractor`。除显式标定对照用例外，不传入 `camera_params`；
直接检查相机模型、原始图像尺寸、特征提取结果、`cameras.params` 中的初始像素焦距
和 `prior_focal_length`。检查在隔离后的 staging 与完整归档重新解压后分别执行。

| 主要合成用例 | runtime.1 实测 px | runtime.2 预期 px |
|---|---:|---:|
| JPEG EXIF / PNG 十进制 | 1,420.5412 | 1,420.5412 |
| PNG 分数 / 压缩 XMP XML 元素 | 2,015,748.0315 | 1,420.5412 |
| 两个非单位分母 | 2,519,685.0394 | 887.8383 |
| 无效或零分母 | 2,015,748.0315 | 614.4000（无焦距先验） |

验收缺失、数值错误、无有效特征或补丁身份不匹配均阻止可用 Artifact 和 Release。
还继续执行已有 JPEG/PNG、RGBA、蒙版、CPU SIFT、匹配、重建、Ceres BA 和离线词汇树
测试。Release 只接受同一构建运行三平台已通过这项新验收的原归档。

独立复测一个已安装的运行包（使用新的空工作目录）：

```powershell
python scripts/runtime/focal_smoke.py --platform windows --colmap <runtime>/bin/colmap.exe --work <new-work-dir>
```

Linux/macOS 传入相应 `--platform` 和 `bin/colmap`。报告位于工作目录的
`focal-validation.json`。不使用私人原始照片作为 CI 验收输入。

## 本地验证状态（2026-11-28）

- 对精确锁定的 OIIO 3.1.14.0 源码，`git apply --check` 成功；生成 overlay 时
  验证了实际锁定 vcpkg commit 和原始 port tree。
- 用真实 MSVC 14.44、OIIO 官方 3.1.14.0 头文件及已发布 OIIO utility DLL
  编译并运行补丁解析函数，31 项用例通过。进一步将应用补丁的真实 `xmp.cpp`
  与补丁新增的 `ImageSpec` / `decode_xmp` 原生测试编译、链接到原有 OIIO API 和 DLL，
  测试结果为 0 个失败。该探测使用隔离的测试程序，不是替换后的完整 OIIO DLL 或 COLMAP 构建。
- 对已发布的 runtime.1 实际执行新的 11 项 COLMAP 焦距验收。5 项对照通过，6 项
  错误分数字段被正确拒绝；证明新门禁能识别原问题，尚不代表新运行包通过验收。
- 本地运行脚本单元测试 56 项全部通过，Ruff 检查/格式与三个 runtime workflow
  的 actionlint 检查均通过。已在实际旧 Windows/Linux 链接命令日志验证 OpenImageIO
  路径审计能识别动态 import library 与静态 archive。
- 尚未提交、推送、触发新版三平台构建或发布。真实修复后 COLMAP 的生效结果、
  macOS 14 实机兼容及 CUDA SIFT / Caspar GPU BA 仍未验证。

历史错误数据库不会被补丁自动改写。切换新运行包时，请使用独立数据库或应用
既有缓存失效流程重新提取特征，再进行匹配与重建。OOOSplat 的正式代码和清单
不由本 fork 修改。
