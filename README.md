# VoiceForge Studio (VoiceForge One-Click TTS Studio)

离线一体化 AI 声音训练与配音工作台，将 **GPT-SoVITS v2Pro** 与 **IndexTTS-2.5** 双引擎整合进同一个纯离线桌面 WebUI，支持从原始音视频直接完成字幕识别、校对切分、一键训练、情绪筛选与批量配音导出。

---

## 核心功能

- **一键 SRT 切分与训练**：放入角色音频或视频，自动完成人声/伴奏分离（可选 UVR5）、离线 ASR 生成带时间轴的 SRT 字幕、按字幕切分并一键启动 GPT-SoVITS 训练（支持 v2Pro / v2ProPlus / v2 / v4）。
- **SRT 字幕交互微调与热词识别**：支持「生成 SRT 后暂停」逐行试听原音频、微调起止时间与文本；支持热词列表与 `错词=>正确词` 规则替换，提升专有名词与人名识别准确率。
- **多条语音自动整理**：支持批量导入零散语音素材，自动去静音、响度均衡与串联试听，整理为高质量训练长音频后再一键送入训练。
- **一句话极速克隆与情绪控制（双引擎）**：同时内置 GPT-SoVITS 与 IndexTTS-2.5 独立隔离环境；IndexTTS-2.5 支持跟随原声、情绪参考音频、八维情绪向量与文本情绪描述控制。
- **AI 语音情绪筛选与参考音频补绑**：内置 `emotion2vec+` 离线情绪识别模型，自动分析素材或参考音频的喜怒哀乐情绪供挑选；支持为已有音色模型补绑或更换参考音频，并兼容 `GAG_tools` 推理预设联动。
- **批量台词配音与字幕打包**：支持多行台词批量合成（自动切句与显存调度），一键导出逐句 WAV、`manifest.txt` 与对齐的 `dubbing_subtitles.srt` 压缩包，方便直接拖入剪辑软件。

---

## 整合包下载（夸克网盘）

> 说明：本 GitHub 仓库仅包含轻量级前端、工作流编排源码、脚本、测试与文档（`studio/`、`frontend/`、`scripts/`、`tests/`、`engines/indextts2/worker_server.py`、`.bat` 启动脚本及文档），不包含体积约 20.90 GiB 的双引擎离线大模型整合包。完整离线整合包请通过下方夸克网盘获取：

- **夸克网盘链接**：https://pan.quark.cn/s/ac99a22c58c1?pwd=PLiN
- **提取码**：`PLiN`
- **夸克 APP 口令**：`/~d5243d0jBh~:/`

下载完成后，建议同时保存网盘内的 `VoiceForge_Studio_20261214.7z.sha256`，核对主包 `VoiceForge_Studio_20261214.7z` 的 SHA256 是否为：

```text
3db22fcbcb11739aad79b4dcb3382bec373b46636810ffd07f08bf38a08f9ea0
```

---

## 分享包文件清单与完整性校验

| 文件名 | 大小 | 说明 |
| --- | --- | --- |
| `VoiceForge_Studio_20261214.7z` | 约 20.90 GiB（22,438,876,680 字节，解压后约 33.18 GiB） | 纯净脱敏版离线整合压缩包（含双引擎、全部离线模型与便携环境，不含任何个人音色与训练记录） |
| `VoiceForge_Studio_20261214.7z.sha256` | 96 字节 | 本发布包对应 SHA256 校验文件，用于核对下载是否完整无损 |
| `README.md` | - | 项目简介、校验方法、原作者致谢与协作说明（本文件） |
| `README_使用指南.md` | - | 详细操作手册、训练参数说明、显存优化与常见问题排查 |
| `致谢与开源声明_LICENSE.txt` | - | 完整的第三方开源项目版权归属、许可证文本与合规使用声明 |

### 下载后校验完整性（Windows PowerShell）

下载完成后，在分享包所在目录打开 PowerShell 执行：

```powershell
Get-FileHash .\VoiceForge_Studio_20261214.7z -Algorithm SHA256
```

本发布包对应 SHA256 校验值应与 `VoiceForge_Studio_20261214.7z.sha256` 完全一致：

```text
3db22fcbcb11739aad79b4dcb3382bec373b46636810ffd07f08bf38a08f9ea0 *VoiceForge_Studio_20261214.7z
```

---

## 快速开始

1. 核对 SHA256 无误后，使用 **7-Zip** 将 `VoiceForge_Studio_20261214.7z` 完整解压到本地有写入权限的目录（建议路径简洁、剩余空间至少保留 40 GiB 以上以便存放解压文件与后续训练缓存）。
2. 进入解压后的文件夹，双击根目录下的 `一键启动_TTS工坊.bat`。
3. 等待命令行完成端口检测（默认从 `9876` 端口开始分配）并在浏览器自动打开工作台界面；如未自动弹出，可复制控制台显示的本机地址访问。
4. 首次使用可在「环境体检与引擎中心」确认 10 项体检均为「就绪」。更多训练与配音细节请阅读同目录的 `README_使用指南.md`。

> 注意：本整合包内置双引擎均基于 CUDA 12.8（PyTorch 2.7/2.8 `cu128`），在适配 RTX 50 系列的同时向下兼容 RTX 40 / 30 / 20 系列显卡（最低覆盖至 GTX 10 系 `sm_61`）。无论使用 50 系还是 40 / 30 / 20 系，均请将 Windows NVIDIA 显卡驱动更新至支持 CUDA 12.8 的版本（建议 572+ 或最新版；若停留在 566 及更旧驱动可能无法调用 GPU）。说明：本整合包当前仅在 RTX 5070 Ti 实机完成全流程验收，40 / 30 / 20 系为基于 CUDA 12.8 架构的向下兼容支持。运行中如需停止服务，可直接关闭启动命令行窗口或按页面提示释放显存。

---

## 重要声明：原创范围、独立性与原作者致谢（Credits & Upstream Licenses）

**本整合包中绝大部分底层核心能力、AI 模型权重与便携运行时环境均来自以下开源社区原作者的杰出成果。**

本项目自身仅编写与维护了面向工作流的 **VoiceForge Studio WebUI 前端、一站式编排后端、SRT 校对切分流水线、双引擎显存与进程调度以及隐私脱敏打包脚本**（该封装部分基于 MIT License 开源）。所有底层引擎、预训练模型及工具的知识产权、署名与许可条款仍完全归各自原作者及权利方所有。

- **非官方与免费分享声明**：本整合包仅作个人免费开源学习与交流分享，**严禁倒卖收费**；本项目与 `RVC-Boss`、花儿不哭 / 白菜工厂1145号员工、`Bilibili IndexTeam`、`AliceNavigator`、`ModelScope / FunASR` 等上游原作者均无任何官方隶属、联合或背书关系。如任一上游权利人对整包分发方式有异议，可随时联系配合调整或仅保留纯源码仓库。
- **IndexTTS-2.5 衍生品法定声明**（依据《bilibili 模型使用许可协议》第 4.1(a) 条及第 9 条）：
  > “该衍生品对原模型所作的任何改动与原模型原始权利人无关，原始权利人对该衍生品不背书、不担保、不承担责任。”

### 上游项目与内置底座归属清单

| 组件 / 项目 | 原作者 / 团队 | 开源地址 / 参考来源 | 适用协议 | 在本整合包中的作用 |
| --- | --- | --- | --- | --- |
| **GPT-SoVITS** | RVC-Boss 等开源贡献者 | https://github.com/RVC-Boss/GPT-SoVITS | MIT License | 核心声音克隆训练、推理引擎及 v2 / v2Pro / v2ProPlus / v4 预训练底模与声纹模型 |
| **GPT-SoVITS Windows 50 系基础整合包与教程** | 花儿不哭 / 白菜工厂1145号员工整合包教程 | https://www.yuque.com/baicaigongchang1145haoyuangong/ib3g1e/xyyqrfwiu3e2bgyk | 基于开源组件整理的免费学习整合包基底与流程参考 | 提供 Windows + NVIDIA RTX 50 系便携环境基底与训练流程设计参考 |
| **IndexTTS-2 / IndexTTS-2.5** | Bilibili IndexTeam | https://github.com/index-tts/index-tts | bilibili 模型使用许可协议（包内 `engines/indextts2/repo/LICENSE_ZH.txt` 与 `LICENSE` 附全文） | 一句话极短克隆、情感音频/向量/文本控制引擎及模型权重 |
| **GPT-SoVITS-Api-GUI / GAG_tools** | AliceNavigator | https://github.com/AliceNavigator/GPT-SoVITS-Api-GUI | MIT License | 推理预设配置同步与 `GAG_v0.4.3.exe` 外部推理工具联动 |
| **FunASR & emotion2vec+** | ModelScope 达摩院开源团队 | https://github.com/modelscope/FunASR | 代码 MIT License / 模型权重（Paraformer、VAD、Punc、`emotion2vec_plus_large`）Apache License 2.0 | 中文离线 ASR 字幕识别与语音情绪识别分类 |
| **Faster-Whisper / Whisper** | SYSTRAN & OpenAI | https://github.com/SYSTRAN/faster-whisper | MIT License | 多语种（日/英/粤/中/韩等）纯离线字幕识别（`faster-whisper-large-v3-turbo`） |
| **Ultimate Vocal Remover (UVR5)** | Anjok07 及社区模型作者 | https://github.com/Anjok07/ultimatevocalremovergui | MIT License | 人声伴奏分离与去混响处理（BS-RoFormer / HP2 / HP5 / FoxJoy DeEcho 权重） |
| **其他内置核心运行库与底座模型** | FFmpeg、哈工大讯飞联合实验室、TencentGameMate、fastText、NVIDIA、Qwen | https://ffmpeg.org 等 | FFmpeg (LGPL v3+)；`chinese-roberta-wwm-ext-large` (Apache-2.0)；`chinese-hubert-base` (MIT)；`fastText lid.176.bin` (CC BY-SA 3.0)；`NVIDIA/BigVGAN` (MIT)；Qwen 情绪微调底座 (Apache-2.0) | 音视频编解码与双引擎文本/声学/语种/声码器底层依赖 |

### 下游约束与商业限制提醒

使用或再次分发本整合包时，请务必同时遵守上述各上游项目的原开源协议：

1. **IndexTTS-2.5 商业门槛**：依据《bilibili 模型使用许可协议》第 2.2 条与第 3.4 条，如您或关联方提供的产品或服务在前一自然月月活跃用户数超过 1 亿，或上一自然年年收入超过 1 亿人民币，必须向原权利人另行申请商业许可；同时不得将 `bilibili indextts2` 或其衍生品用于改进任何竞争性商业 AI 模型。
2. **禁止高风险场景部署**：依据上述协议第 4.2 条，禁止将相关模型及其衍生品直接或间接部署于医疗诊断、自动驾驶、军事、关键基础设施控制、大规模生物识别监控、自动化决策（如信贷、就业评估）等高风险场景。
3. **下游传递义务**：若您基于本整合包继续分发衍生版本，需保留全部原始版权声明与许可证文本（包括 `engines/indextts2/repo/LICENSE_ZH.txt`），并要求下游接收方同样遵守相关协议条款。

---

## 协作与开发说明（AI Co-Authoring）

本整合工具台的构想与工程落地由多方协作完成：

- **项目发起、流程设计与实机验收**：仓库作者本人（提出从原音频到 SRT 校对切分、多条音频整理、情绪筛选与双引擎整合的核心工作流需求，并在 NVIDIA RTX 5070 Ti 实机环境反复测试与定位缺陷）。
- **核心代码编写、测试验收与封存打包**：**Antigravity（Google Gemini）** 与 **Codex（OpenAI）** 协作完成全栈前后端代码实现、重构审查、149 条单元测试、双引擎离线压力测试、RTX 5070 Ti 实机训练验证及隐私脱敏封存打包。

---

## 合规与负责任使用声明

- 请仅使用您本人拥有合法授权的声音素材，或用于合法合规的同人创作、学术研究与个人学习测试。
- **严禁**将本工具及其生成的音频用于冒充他人身份、电信诈骗、诽谤造谣、恶意传播或任何违反法律法规及公序良俗的用途。
- 使用者需自行承担因音频素材来源、模型使用及输出内容发布所产生的一切法律责任。
