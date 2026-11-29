<!-- SPDX-License-Identifier: BSD-3-Clause -->
# 官方版本更新与运行包维护

本仓库维护 COLMAP 的构建、验收和分发，不把 fork HEAD 作为算法源码。
官方源码在构建时按发布配置指定的 Git commit 独立检出并校验；现有上游源码树
和历史提交保留原样。普通 push 仅运行轻量脚本检查，完整构建和 Release 保持手动触发。

## 配置组织

```text
scripts/runtime/
  config.py
  config/
    active-profile.json
    profiles/4.2.1-runtime.2.json
    profiles/4.3.0.dev0-66c958b2-hip-experimental.1.json
    toolchains/cuda-13.2-cmake-4.3.2-v1.json
    toolchains/rocm-10.1-cmake-4.3.2-v1.json
    resources/runtime-assets-v1.json
  compat/colmap_4_2.py / colmap_4_3_dev_hip.py
  patches/series.json
  patches/openimageio-3.1.14.0-xmp-rational.patch
  runtime.py / bundle.py / smoke.py / release.py / hip.py / hip_smoke.py
```

`active-profile.json` 指定当前默认稳定配置。不同发布配置共存于 `main`，不为 HIP 实验版创建独立分支。
手动构建和发布的 `profile` 输入显式选择配置；本地通过 `COLMAP_RUNTIME_PROFILE` 选择。
发布配置记录官方版本、源码 SHA、运行时
修订号、显式兼容适配器、功能开关、macOS 额外依赖、vcpkg registry baseline、
锁定的 OpenImageIO 基础 port 和启用的补丁 ID，并引用工具链与资源配置。
工具链配置包含全部官方下载地址与摘要、CUDA 组件及架构、编译工具版本、vcpkg
工具提交、macOS 的部署目标与 OpenMP 源码锁；资源配置包含离线词汇树和 MSVC 许可证。

配置由 `config.py` 统一解析为原有脚本所用的有效 `LOCK`，不再同时维护旧的单体
`toolchain-lock.json`。当前 4.2.1-runtime.2 的有效锁内容完全沿用重构前的值。
`vcpkgCommit` 是依赖构建工具的提交，`vcpkgRegistryBaseline` 是上游源码
`vcpkg-configuration.json` 决定的依赖版本基线；二者分别验证，不应混为一谈。
当前锁定的 4.2.1 上游提交中二者均为 `127402f1c75bb3d5ff6bce04b285faa4930a5aca`。
不要从 fork 工作树推断该值：其保留的开发期源码属于 `4.3.0.dev0`，baseline 不同。

在仓库根目录执行以下命令可查看完整解析后的配置，不会启动构建：

```sh
python -c "import sys,json; sys.path.insert(0,'scripts/runtime'); from config import load_profile; print(json.dumps(load_profile().snapshot(),indent=2,ensure_ascii=False))"
```

构建的 `logs/resolved-profile.json` 保存完整配置快照。`BUILD-INFO.json`、分发清单
和各构建阶段的 `state.json` 记录 `profileId`、`compatibilityAdapter`、
`resolvedProfileSha256` 与 `toolchainLockSha256`。旧字段 `toolchainLockSha256`
现在是解析后有效锁对象的 SHA-256；两个哈希均使用排序键、紧凑分隔符、UTF-8 和
末尾一个 LF 的规范 JSON，避免 checkout 换行差异影响身份。后续阶段发现当前解析
配置或保存的快照变化会拒绝继续；使用新短路径工作根目录重新构建，而不是混用旧状态。
算法源码提交与构建脚本提交仍单独记录。

## 更新到下一官方版本

1. 通过本地 `upstream` remote 查看官方仓库与发行标签；例如 `git fetch upstream --tags`。
   选择正式发布的版本和完整 40 位 commit，不使用浮动的 `main` 作为源码版本。
   不对维护分支直接执行 GitHub Sync fork 合并，也不需要迁移 Caspar 生成文件。
2. 在更新分支中复制原有版本配置为新 `profiles/<版本>-runtime.<修订>.json`，
   使 `id`、`colmapVersion`、`runtimeRevision` 和文件名一致，更新 `upstreamCommit`。
   新官方版本从 `runtime.1` 开始；同一官方版本的打包修订单独递增。
3. 核对官方 CMake 开关、依赖 manifest/registry baseline、CLI 和数据库格式。
   工具链及资源兼容时保持引用不变；若确实需要新工具链、依赖或词汇树，
   使用新配置编号并验证官方来源及哈希。已发布配置和旧资源锁不再改写。
4. 新配置显式指定 `compatibilityAdapter`。现有 `colmap_4_2` 处理 4.2.x 的接口，
   不代表任意新版本都已兼容；4.3 等不同接口版本须先增加经审核的适配器。
   适配器负责版本/CMake 检查、CLI 参数、SQLite 相机/特征/匹配读取及 pair ID 解码。
   回归测试的期望数值、蒙版和闭环验收标准保持独立，不能为通过升级而任意降低。
5. 按下一节核对依赖补丁，把候选配置加入构建与发布工作流的 `profile` 选项，
   运行 Ruff 和脚本单元测试。随后手动选择候选 `profile` 与 `platform=all`。
   正式版须三平台实际编译、打包和重新解压验收成功；实验版须其声明的全部平台通过。
   只有完成稳定版本升级验收后才同步 `active-profile.json` 和两个工作流默认值。

依赖缓存依据实际工具链、上游依赖 manifest/overlay、registry baseline、基础 port、
补丁及构建配方计算，不以发布编号或 fork commit 为无条件失效因素。兼容的依赖配置
可以复用原有缓存；实际配方、ABI 或工具链发生变化时使用新的兼容前缀。

## 依赖补丁生命周期

活动配置通过 `patchIds` 选择 `patches/series.json` 中登记的补丁。
当前选择 `oiio-xmp-rational-3.1.14.0-p2`，仍在 vcpkg 的锁定、独立 OpenImageIO
port 中应用原有 XMP 分数修复，保持补丁内容、SHA-256、适用基础 tree 与实际
port-version 校验。补丁版本变化或不适用时构建失败，不自动跳过或模糊应用补丁。

若未来官方 OpenImageIO 修复已经进入依赖 port：

- 新建发布配置，锁定实际上游 OpenImageIO 版本、源码提交、基础 port tree/port-version
  和源归档 SHA-512。
- 将新配置的 `patchIds` 设为 `[]`。构建系统复制该精确的未修改基础 port 作为 overlay，
  校验所安装的 version/port-version 和 ABI，记录明确的 `openImageIOPatch: null`。
- 继续执行原来的 JPEG/PNG XMP 焦距、无效元数据、显式标定优先级以及全套运行包验收。
  仅在真实验收证明官方修复生效后，才可交付不带本地补丁的新运行包。旧补丁与旧配置仍保留。

目前只有 OpenImageIO vcpkg port 修复机制；没有通用 COLMAP 算法源码补丁执行器。
AMD HIP 支持直接使用官方开发提交中的现有实现，独立工具链、适配器和发布身份均保存在 `main`。
不把 HIP 修改混进稳定版的源码、依赖缓存或 Release 标签。详见 [AMD 实验版](runtime-amd-experimental.md)。

## 复现、验证与发布

继续使用 [运行包分发说明](runtime-distribution.md) 中已有的 `runtime.py` 分阶段命令、
独立短目录、手动 Actions 构建及 Release 入口。在两个入口选择同一个 `profile`。
发布只使用同一次成功构建、同一尝试编号和同一配置的所有原归档，不重新编译或覆盖已有版本。
`runtime_revision` 留空时使用该配置中的修订号；填写时必须精确匹配。
AMD 实验版发布时标记为 pre-release 且不设为 Latest，稳定版的正式发布规则不变。

CUDA 元数据测试样本保持官方原始字节。`tests/fixtures/.gitattributes` 禁止 Git
对它们执行 LF/CRLF 转换；完整下载哈希和不同换行形式的解析测试仍是两个独立要求。
这修复了此前 Linux 轻量 CI 中 Windows CUDA 样本哈希不匹配的问题。

本地检查命令保持不变：

```sh
python -m ruff check scripts/runtime
python -m ruff format --check scripts/runtime
python -m unittest discover -s scripts/runtime/tests -v
```

版本、适配器、补丁和元数据测试通过不等同于真实三平台构建成功。GPU SIFT 与真实
Caspar GPU BA 未执行时仍标注“未验证”，不因维护结构变化而改变验收边界。
