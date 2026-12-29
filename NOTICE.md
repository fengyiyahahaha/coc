# 来源和第三方许可

本仓库维护者于 2026-12-28 修改了 [yidijimao233/zhenyan v0.4](https://github.com/yidijimao233/zhenyan/tree/v0.4)。修改涉及国服外观特征、截图适配、人工核对、编辑菜单、选位流程、高清修复和构建辅助文件。详见 [README.md](README.md)。上游许可证原文保留在 [LICENSE](LICENSE)。

### 本地修改版补充

- 发布副本清理了编辑菜单模型说明字段中的本机构建路径。训练者、授权及其余模型元数据保持不变，计算图和权重保持不变。
- 沿用原作者随源码提供的样图、菜单参考素材、建筑及城墙模型。新增的外观特征来自本地阵研资料，编辑菜单模型来自两张本地提供的编辑画面及其增强样本。原始个人截图和训练缓存未随附。游戏美术与商标不因开源而取得额外授权。
- 构建启动器来自 Gradle 8.9，校验值见 [Gradle 官方清单](https://gradle.org/release-checksums/)。[licenses](licenses/) 附有 Gradle、Python、部分设备端运行库和对应版本 ONNX Runtime 的许可与第三方声明。具体组成随平台和依赖版本变化。另见 [Chaquopy](https://github.com/chaquo/chaquopy)、[AndroidX](https://developer.android.com/jetpack/androidx)、[Material Components](https://github.com/material-components/material-components-android)。

### 上游声明

- **训练数据**：检测模型的训练用到了 [Find This Base 的 “Clash of Clans” 数据集](https://universe.roboflow.com/find-this-base/clash-of-clans-vop4y)（Roboflow Universe，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)），类别有改动。
- **训练工具**：[Ultralytics YOLO](https://github.com/ultralytics/ultralytics)，AGPL-3.0。模型和本仓库因此也按 AGPL-3.0 发布。
- **安装包里带的库**：
  - 安卓这边：AndroidX、Material Components、Kotlin 标准库和协程库、微软 1DS（Apache-2.0），ONNX Runtime（MIT），Chaquopy（MIT）。
  - Python 这边：Python 3.12（PSF-2.0）、NumPy（BSD-3-Clause）、Pillow（MIT-CMU）。
  - 它们用到的底层库：OpenSSL 3（Apache-2.0）、SQLite（公有领域）、OpenBLAS（BSD-3-Clause）、libgfortran（GPL-3.0，附 GCC 运行库例外）、libjpeg-turbo（IJG、BSD-3-Clause 和 zlib）、FreeType（FTL）、LLVM libc++（Apache-2.0，附 LLVM 例外）、Mozilla 的根证书列表（MPL-2.0）。
  - 还带着 setuptools（MIT）、pyelftools（公有领域），以及 bzip2 和 liblzma（许可见各自的项目）。
  - 以上不是全部，安装包里还有这些库自己带的依赖。
- **遥测**：ONNX Runtime 自带微软的遥测代码（1DS）。应用没有申请联网权限，什么都发不出去。
- **游戏画面**：截图、图标的版权属于 Supercell，不在 AGPL-3.0 的授权范围里。

This material is unofficial and is not endorsed by Supercell. For more information see Supercell's Fan Content Policy: www.supercell.com/fan-content-policy.


### 2026-12-29 本机 V1.6

新增可选的剩余陷阱与特斯拉电磁塔补摆、仓库识别与落点检查。沿用 V1.5 发布包的模型与图标，保留上游许可和署名。


### 2026-12-29 本机 V1.6.1

调整主阵结束检查、菜单状态判断和补摆仓库读取。首次说明支持直接跳过。上游模型及其许可与署名保持不变。


### 2026-12-29 本机 V1.6.2

修改陷阱与特斯拉电磁塔补摆的空地计算、边界检查、撤回操作和结果提示。模型、仓库图标和第三方许可保持不变。


### 2026-12-29 本机 V1.6.3

修改陷阱和电磁塔撤回后的库存确认，加入诊断报告、日志历史与手动 ZIP 导出，新增相关测试。建筑识别模型、图标和第三方许可保持不变。


### 2026-12-29 本机 V1.6.4

修复少量露绿的弹簧陷阱预览误退，在补摆过程中核对同类卡片的扣减顺序，比较空中炸弹图标并记录落点依据。追加离线测试和说明。未修改识别模型、仓库图标库与第三方许可。
