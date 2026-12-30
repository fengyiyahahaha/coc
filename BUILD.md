# 从源码构建阵眼 V1.8.3

这是构建已提供模型的 Android 应用所需的源码包。训练模型的私人截图、原始训练集、开发者的签名密钥和机器配置不随附。无需重新训练。以下步骤以 Windows x64 为例。

## 1. 准备源码和工具链

完整解压本版源码 ZIP，保留附带的模型。请保留所有目录层级，进入可以看到 `build_android.py` 的那一层。建议目录如 `D:\ZhenyanHD`，避免路径过长、空格和非 ASCII 字符。

| 工具 | 本版配置 |
| --- | --- |
| [JDK](https://adoptium.net/temurin/releases/?version=17) | 17，JAVA_HOME 指向 JDK 根目录 |
| [Python](https://www.python.org/downloads/windows/) | 3.13，安装时包含 pip 和 Python Launcher |
| [Android SDK](https://developer.android.com/studio) | 在 SDK Manager 安装 Android 15 的 SDK Platform 35 和 Android SDK Build-Tools 34.0.0，接受相关许可 |
| [Gradle Wrapper](https://docs.gradle.org/current/userguide/gradle_wrapper.html) | 已附 8.9 的启动器与发行文件校验值，首次运行会下载 Gradle |
| 构建插件 | Android Gradle Plugin 8.7.3、Kotlin 2.0.21、Chaquopy 17.2.0 |
| 设备端运行库 | ONNX Runtime Android 1.32.0、Python 3.13、NumPy 1.26.2、Pillow 11.0.0 |

在解压目录的地址栏输入 `powershell` 并回车。用本机实际路径配置变量。已配置的项目可以跳过。下面的路径只用于示范，不要把不存在的目录设为 JAVA_HOME。

```powershell
$env:JAVA_HOME = 'C:\Java\jdk-17'
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
& "$env:JAVA_HOME\bin\java.exe" -version
py -3.13 --version
py -3.13 -m pip --version
Test-Path "$env:ANDROID_HOME\platforms\android-35\android.jar"
Test-Path "$env:ANDROID_HOME\build-tools\34.0.0\aapt.exe"
```

最后两条应显示 True。安卓 SDK 不在默认目录时，按 Android Studio 的 SDK Manager 中 Android SDK Location 改写 ANDROID_HOME。找不到 py 时，可以用 Python 3.13 的解释器路径替换 `py -3.13`。

## 2. 校验和编译

```powershell
py -3.13 build_android.py --check
py -3.13 build_android.py
```

第一条仅检查资源，第二条也会自动执行同样的检查。网页仓库根目录的 `detector.onnx.001` 与 `detector.onnx.002` 会按顺序恢复成 `mobile_assets/detector.onnx`，先比对 SHA-256 再写入。完整 ZIP 已含整份模型。校验清单 `resources.sha256` 覆盖模型、图片、特征文件和 Wrapper JAR。如使用了网页仓库且要运行旧版其他工具，先运行一次 `--check`。

脚本会将源码同步到 `build/android-hd`，调用 Wrapper 执行 `:app:assembleRelease`。该目录仅供生成，重复执行会更新同步的生成内容。请在项目根目录的 android、coc_vision 和 autoplace 中修改代码。构建需要能访问 Gradle、Google Maven、Maven Central、Gradle Plugin Portal 和 Python 依赖源。仅当已缓存对应环境的全部依赖时可尝试 `py -3.13 build_android.py --offline`。

## Android 依赖与离线构建

本版运行时为 Python 3.13。Android 上的 NumPy 1.26.2、Pillow 11.0.0 和底层依赖来自 [Chaquopy Android 索引](https://chaquo.com/pypi-13.1/)，电脑测试环境单独安装。Gradle 先根据 `android/app/phone-wheels.sha256` 准备和校验 14 个 Android wheel，再由 Chaquopy 从已校验目录安装。联网仅发生在构建工具中。

如已有这 14 个文件，可将环境变量 `ZHENYAN_WHEELS` 指向它们所在的目录。校验失败时检查具体文件名与构建号，不要关闭校验。离线构建还要提前准备 Gradle 8.9 发行包、插件和 Maven 依赖，包括 Chaquopy 17.2.0 对应的 Python 3.13 资源。本机复核使用 Python 3.13.16、已缓存的依赖和 Gradle 8.9。

ARM64 满足 16 KB 静态对齐检查，尚未在 16 KB 设备实测。x86_64 的部分运行库仍按 4 KB 对齐。参考 [Android 页大小指南](https://developer.android.com/guide/practices/page-sizes) 和 [Chaquopy 更新记录](https://chaquo.com/chaquopy/doc/current/changelog.html)。

成功后 APK 位于以下位置。

```text
build/android-hd/app/build/outputs/apk/release/app-release.apk
```

本版配置生成 arm64-v8a 与 x86_64 通用测试包，包名 `com.cocvision.demo`，versionCode 为 24。程序版本号须与 `autoplace/phone.py` 中的 ENGINE_REV 同步。Release 构建使用构建机的开发测试证书，首次构建时由安卓工具生成。构建时间和签名等会导致自己编译的 APK 与发布文件散列不同，无法保证覆盖安装。正式分发前请按 [Android 签名指南](https://developer.android.com/studio/publish/app-signing) 配置并妥善保管自己的发布密钥，切勿将私钥和密码提交到仓库。

## 3. 可选的离线单元测试

在源码根目录执行。以下测试使用本地文件和模拟输入，不连接游戏。完整构建无需在电脑端另装 ONNX Runtime，运行电脑端推理工具时才需安装。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "numpy==2.5.5" "pillow==13.0.0"
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

## 4. 排错

- 报缺文件或校验不匹配时，先检查是否只解压了部分内容，或混用了两个版本的文件。使用同一标签的完整 ZIP 重新解压到空目录。
- Gradle 首次下载受网络影响。请先确认能访问官方依赖源，保留发行包哈希校验。
- 如果编译中报告 Python 版本不对、SDK 不存在或 JDK 不兼容，检查第 1 步工具链。脚本以当前运行脚本的解释器作为 BUILD_PYTHON。
- 安装时提示签名冲突，请先确认包名与原安装来源。不要在未备份所需数据时卸载现有应用。

上游参考 [AGP 8.7 兼容性](https://developer.android.com/build/releases/past-releases/agp-8-7-0-release-notes)、[Chaquopy 配置](https://chaquo.com/chaquopy/doc/current/android.html) 和 [Gradle 8.9 官方校验值](https://gradle.org/release-checksums/)。
