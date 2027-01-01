# 满穗 GPT-SoVITS v2 语音合成

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![GPT-SoVITS](https://img.shields.io/badge/GPT--SoVITS-v2-4B8BBE)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-4.44.1-FF7C00?logo=gradio&logoColor=white)
![License](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)
![Release](https://img.shields.io/badge/release-v1.0-blue)

基于 GPT-SoVITS v2 的满穗（穗穗）音色语音合成项目：一套可以直接跑起来的 Gradio 网页界面、三组官方训练权重、104 句语气参考音频，以及一套"提词稿到成品音频 + 字幕"的批量配音脚本。CPU 就能跑，不需要显卡。

仓库只放代码和文档，模型权重与训练集放在 Release 里，安装脚本会自动下载。

Release 里有两个资源：`mansui-voice-v2.zip`（737 MB，GPT-SoVITS 说话模型）和 `mansui-sovits4.1.7z`（534 MB，Sovits 4.1 虚拟歌姬模型）。想从零开始照着做，直接看 **[docs/使用教程.md](docs/使用教程.md)**；本文件是完整手册，教程是浓缩版流程。

## 目录

- [使用教程（推荐先看）](docs/使用教程.md)
- [一、这是什么](#一这是什么)
- [二、能做什么](#二能做什么)
- [三、仓库结构](#三仓库结构)
- [四、环境要求](#四环境要求)
- [五、部署步骤](#五部署步骤)
- [六、使用步骤](#六使用步骤)
- [七、实测性能](#七实测性能)
- [八、常见问题排查](#八常见问题排查)
- [九、配置项](#九配置项)
- [十、模型来源与使用声明](#十模型来源与使用声明)

## 一、这是什么

GPT-SoVITS 是一个少样本语音克隆框架：给一段 3 到 10 秒的参考音频和它对应的文字，就能用同一套模型合成任意文本的语音，并且**参考音频的语气会直接影响输出**。同一句话，换一段"委屈"的参考音频和换一段"轻快"的参考音频，出来的效果完全不同。

本仓库做的事情：

1. 把上游 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 的推理流程收敛成一个最小可运行集合，去掉训练、标注、ASR 等用不到的重依赖；
2. 针对"满穗/穗穗"这套权重做了适配：三组权重一键切换、104 句参考音频按语气分类、参数默认值按这套模型调过；
3. 提供一个只做一件事的网页界面（选模型、选参考音频、输文本、合成、试听、自动保存）；
4. 提供命令行工具链：按提词稿分段合成、按标注插入停顿、拼接、导出 SRT、用语音识别回听校验并重抽发音不准的段落。

试听样例在 `samples/` 目录：

| 文件 | 时长 | 说明 |
|---|---|---|
| `新年提词配音_40秒版.mp3` | 39.97 s | 由 47 秒版整体提速 1.185 倍（保持音调） |
| `新年提词配音_47秒版.mp3` | 47.39 s | 原生合成，未做时间拉伸 |
| `新年提词配音_慢速抒情版.mp3` | 53.94 s | 原生合成，语速最慢，最贴近"深夜安慰"的基调 |

这三段都是按 `voiceover/script.md` 的提词稿，用本仓库的脚本生成的，可以当作效果基准。

## 二、能做什么

| 任务 | 支持 | 说明 |
|---|---|---|
| 任意文本合成满穗音色 | 支持 | 中文、英文、中英混合，网页或命令行都可以 |
| 用参考音频控制语气 | 支持 | 104 句参考音频，委屈、温柔、坚定、轻快等语气都有对应样本 |
| 上传自己的参考音频做音色迁移 | 支持 | 3 到 10 秒干声效果最好，网页"使用自定义参考音频"里上传 |
| 三组权重切换 | 支持 | `suisui` 一组、`mansui` 两组，网页单选切换，约 2 秒完成 |
| 批量配音并导出字幕 | 支持 | `voiceover/` 下的脚本，输出 WAV、MP3、SRT、JSON 时间轴 |
| 合成结果的发音校验 | 支持 | faster-whisper 回听打分，发音含糊的段落换参考音频重抽 |
| 网页实时试听 | 支持 | Gradio 4，结果直接在页面播放并落盘到 `outputs/` |
| 二次开发 | 支持 | `app.py` 里的 `TTS_PIPE.run(inputs)` 可以直接在 Python 里调用 |
| 唱歌 / 虚拟歌姬 | 另用 Sovits 4.1 | Release 里的 `mansui-sovits4.1.7z` 是 Sovits 4.1（so-vits-svc 4.1-Stable）的模型，需要另建一套环境，步骤见 [docs/使用教程.md](docs/使用教程.md) 第三章 |
| 训练 / 微调 | 不支持 | CPU 训练不现实，请用官方 WebUI 配合 GPU |
| 实时流式输出 | 不支持 | CPU 上实时率约 1.7 倍，一段 5 秒的话要算 8 到 10 秒 |

## 三、仓库结构

```
.
├── app.py                    # Gradio 网页界面（推理台）
├── config.py                 # 路径与运行参数，所有脚本共用
├── install.sh                # 一键安装：环境、框架、底模、权重
├── start.sh                  # 启动网页服务
├── requirements.txt          # Python 依赖（torch 由 install.sh 单独装）
├── samples/                  # 三段试听样例
├── voiceover/
│   ├── script.md             # 提词稿与 20 段参数表
│   ├── make_voiceover.py     # 按提词稿分段合成
│   ├── assemble.py           # 拼接 + 停顿 + 淡入淡出 + 导出 SRT
│   ├── fix_segments.py       # 多参考音频抽卡 + 语音识别打分，自动挑最准的一条
│   ├── gen_candidates.py     # 只生成候选音频（批量）
│   └── asr_candidates.py     # 对候选音频识别打分
├── docs/
│   └── 使用教程.md            # 从零开始的完整流程：下载、部署、说话、唱歌、出片
└── LICENSE                   # GNU AGPL-3.0
```

安装完成后，仓库目录下还会多出三个不进版本管理的目录：

```
GPT-SoVITS/                   # 上游框架，含 GPT_weights_v2 / SoVITS_weights_v2 / pretrained_models
models/穗穗语音训练集/         # 104 句参考音频与 sui.list
outputs/                      # 网页合成的结果
```

## 四、环境要求

| 项目 | 最低 | 推荐 | 说明 |
|---|---|---|---|
| 系统 | Ubuntu 20.04 / Windows 10 / macOS 12 | Ubuntu 22.04 | 脚本是 bash，Windows 用 WSL 或按 5.3 手动装 |
| Python | 3.10 | 3.10 | 3.11 也能跑，3.12 以上依赖容易冲突 |
| 内存 | 6 GB | 8 GB | 进程常驻约 3 GB，切换权重时有峰值 |
| 磁盘 | 4 GB | 6 GB | 框架约 300 MB，底模 1.2 GB，权重与训练集 740 MB，虚拟环境约 1.5 GB |
| 显卡 | 不需要 | 4 GB 以上显存 | CPU 可跑；有显卡时设 `GSV_DEVICE=cuda` 会快很多 |
| 其他 | git、curl、unzip、ffmpeg | 同左 | ffmpeg 用于 MP3 导出和响度处理 |

## 五、部署步骤

### 5.1 一键安装（Linux / macOS）

```bash
git clone https://github.com/Miyukiru/mansui-gpt-sovits.git
cd mansui-gpt-sovits
bash install.sh
```

仓库是公开的，克隆和下载发布包都不需要令牌。如果哪天改回私有，克隆和下载需要先认证（`gh auth login`），或者给 `install.sh` 传 `GH_TOKEN`。

脚本会依次完成：

1. 检查 git、curl、unzip 和 Python 版本；
2. 创建虚拟环境 `.venv` 并安装 PyTorch（默认 CPU 版）；
3. 按 `requirements.txt` 安装其余依赖；
4. 克隆 GPT-SoVITS 到 `GPT-SoVITS/`，并检出验证过的提交 `6d51ffce`；
5. 从 Hugging Face 下载 9 个预训练底模文件（约 1.2 GB）；
6. 从本仓库的 Release 下载 `mansui-voice-v2.zip`（约 740 MB）并解压到对应目录；
7. 逐项检查文件是否齐全，打印参考音频数量。

常用参数（都是环境变量，写在命令前面即可）：

```bash
# NVIDIA 显卡版
TORCH_INDEX=https://download.pytorch.org/whl/cu121 bash install.sh

# 国内网络换底模镜像
HF_ENDPOINT=https://hf-mirror.com bash install.sh

# 指定 Python 解释器
PYTHON_BIN=/usr/bin/python3.10 bash install.sh
```

如果仓库是私有的，下载 Release 需要令牌：

```bash
GH_TOKEN=ghp_xxxxxxxx bash install.sh
```

安装成功的标志是最后一段检查全部为 `OK`，并且打印"参考音频数量：104"。`install.sh` 只装说话模型，虚拟歌姬模型需要单独下载 `mansui-sovits4.1.7z`，见 [docs/使用教程.md](docs/使用教程.md)。装完直接启动：

```bash
bash start.sh
```

浏览器打开 `http://127.0.0.1:9874`。

### 5.2 手动安装（分步）

不想跑脚本，或者想自己控制每一步，按下面五步来。

**第一步：准备 Python 环境**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip wheel setuptools
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**第二步：拉取 GPT-SoVITS 框架**

```bash
git clone --filter=blob:none https://github.com/RVC-Boss/GPT-SoVITS.git
cd GPT-SoVITS
git checkout 6d51ffceafbf240145619af4c92408a6e54b7924
cd ..
```

固定这个提交是因为本仓库的 `config.py` 和 `app.py` 按它的接口写（`TTS_Config` 用 `{"custom": {...}}` 结构、`run()` 返回生成器、权重相对仓库根目录加载）。上游后续版本改过配置结构，直接拉最新版可能对不上。

**第三步：下载预训练底模**

放到 `GPT-SoVITS/GPT_SoVITS/pretrained_models/` 下，目录结构如下：

```
pretrained_models/
├── chinese-hubert-base/
│   ├── config.json
│   ├── preprocessor_config.json
│   └── pytorch_model.bin
├── chinese-roberta-wwm-ext-large/
│   ├── config.json
│   ├── tokenizer.json
│   └── pytorch_model.bin
├── gsv-v2final-pretrained/
│   ├── s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt
│   ├── s2G2333k.pth
│   └── s2D2333k.pth
└── fast_langdetect/            # 空目录即可，语言检测会把缓存写进来
```

全部来自 `lj1995/GPT-SoVITS` 仓库，用 curl 批量下载：

```bash
BASE=GPT-SoVITS/GPT_SoVITS/pretrained_models
for f in \
  chinese-hubert-base/config.json \
  chinese-hubert-base/preprocessor_config.json \
  chinese-hubert-base/pytorch_model.bin \
  chinese-roberta-wwm-ext-large/config.json \
  chinese-roberta-wwm-ext-large/tokenizer.json \
  chinese-roberta-wwm-ext-large/pytorch_model.bin \
  gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt \
  gsv-v2final-pretrained/s2G2333k.pth \
  gsv-v2final-pretrained/s2D2333k.pth ; do
  mkdir -p "$BASE/$(dirname "$f")"
  curl -fSL -o "$BASE/$f" "https://huggingface.co/lj1995/GPT-SoVITS/resolve/main/$f"
done
mkdir -p "$BASE/fast_langdetect"
```

**第四步：下载满穗权重与训练集**

```bash
curl -fSL -o mansui-voice-v2.zip \
  https://github.com/Miyukiru/mansui-gpt-sovits/releases/download/v1.0/mansui-voice-v2.zip
unzip mansui-voice-v2.zip -d .tmp_release

mv .tmp_release/mansui-voice-v2/GPT_weights_v2   GPT-SoVITS/
mv .tmp_release/mansui-voice-v2/SoVITS_weights_v2 GPT-SoVITS/
mkdir -p models
mv .tmp_release/mansui-voice-v2/穗穗语音训练集    models/
mv .tmp_release/mansui-voice-v2/AI训练集说明.txt  models/
rm -rf .tmp_release mansui-voice-v2.zip
```

压缩包内容：

```
mansui-voice-v2/
├── GPT_weights_v2/          # 三个 GPT 权重，各约 148 MB
│   ├── suisui-e15.ckpt
│   ├── mansui-e10.ckpt
│   └── mansui-e5.ckpt
├── SoVITS_weights_v2/       # 三个 SoVITS 权重，各约 82 MB
│   ├── suisui_e8_s184.pth
│   ├── mansui_e8_s648.pth
│   └── mansui_e4_s324.pth
├── 穗穗语音训练集/            # 104 句参考音频 + sui.list（每行：路径|名称|语言|文本）
└── AI训练集说明.txt           # 原作者写的说明
```

**第五步：启动**

```bash
export GSV_PORT=9874
python app.py
```

终端出现 `模型加载完成，用时 13.0s` 之后，浏览器访问 `http://127.0.0.1:9874` 即可。

### 5.3 Windows 部署

`install.sh` 是 bash 脚本，Windows 上有两个选择。

**方案 A：WSL2（推荐）**

在 WSL2 的 Ubuntu 里照 5.1 执行，Windows 浏览器访问 `http://127.0.0.1:9874` 能直接打开。显卡直通需要额外配置，CPU 模式开箱可用。

**方案 B：conda 手动装**

```powershell
conda create -n gsv python=3.10 -y
conda activate gsv
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

git clone --filter=blob:none https://github.com/RVC-Boss/GPT-SoVITS.git
cd GPT-SoVITS
git checkout 6d51ffceafbf240145619af4c92408a6e54b7924
cd ..
```

然后照 5.2 的第三、第四步下载底模和权重。Windows 下把路径分隔符换成 `\`，`mv` 换成 `move`，`mkdir -p` 换成 `mkdir`。最后 `python app.py` 启动。需要额外装一个 ffmpeg，并把 `ffmpeg.exe` 所在目录加进 `PATH`。

### 5.4 验证安装

不想开网页，先跑个最小验证：

```bash
python - <<'PY'
import config
config.enter_gpt_sovits()
from GPT_SoVITS.TTS_infer_pack.TTS import TTS
pipe = TTS(config.tts_config())
print("模型加载成功")
PY
```

能打印"模型加载成功"就说明框架、底模、权重、依赖都齐了。完整跑一次合成用 5.5 的第一条命令。

## 六、使用步骤

### 6.1 网页界面：合成一段语音

打开 `http://127.0.0.1:9874`，按下面顺序操作：

1. **选模型**：左侧"模型（GPT + SoVITS 权重组合）"三选一，默认是作者推荐的 `suisui-e15 + suisui_e8_s184`。切换大约 2 秒，下面的"当前模型"会刷新。
2. **选参考音频**：下拉框里是 104 句训练集音频，每项显示"文件名 + 前 34 个字"。选中后右边"参考音频文本"会自动填好，可以直接点播放试听。
3. **写要合成的文本**：右上文本框，一次建议不超过 200 字，支持中英混合。多句会自动按标点切分。
4. **选语言**：默认"自动识别"，纯中文稿选"中文"更稳。
5. **调参数（可选）**：展开"高级参数"，一般不用动；想让语速慢一点就把"语速"调到 0.85 到 0.95。
6. **点"开始合成"**：CPU 上 5 秒语音大约等 8 到 10 秒。结果会在页面播放，同时存到 `outputs/mansui_年月日_时分秒.wav`，下方显示音频时长、耗时和实时率。

想用自己录的参考音频：展开"使用自定义参考音频"，上传 3 到 10 秒的干声，并在"参考音频文本"里填上这段音频对应的文字（文字必须和音频内容一致，否则会读错）。

### 6.2 参数怎么调

| 参数 | 默认 | 范围 | 作用 | 调整建议 |
|---|---|---|---|---|
| 语速 | 1.0 | 0.6 - 1.6 | 直接缩放语速 | 慢一点用 0.85 到 0.95，超过 1.4 容易含糊 |
| 随机种子 | -1 | 整数 | -1 表示每次随机 | 抽到满意的一条后把种子固定下来，复现同一条 |
| top_k | 15 | 1 - 50 | 采样候选数 | 调小更稳更平，调大更活但容易飘 |
| top_p | 1.0 | 0.1 - 1.0 | 核采样阈值 | 一般保持 1.0；想更保守用 0.9 |
| temperature | 1.0 | 0.1 - 1.5 | 采样温度 | 调低更平稳，调高起伏更大 |
| 重复惩罚 | 1.35 | 1.0 - 2.0 | 抑制重复吐字 | 出现"卡带"时往上加到 1.4 到 1.5 |

经验：**换参考音频的效果远大于调参数**。同一段文本，用 14 号（委屈）和用 49 号（偏暖）做参考，出来的语气差别比调任何参数都明显。参数只在语气选对之后做微调。

### 6.3 参考音频怎么选（关键）

104 句参考音频的语气分布（在 `models/穗穗语音训练集/` 下，文件名就是编号）：

| 编号 | 参考文本（节选） | 适合的语气 |
|---|---|---|
| 14 | 我...我就是不会唱啊，词儿我倒是记得，但肯定唱不好。 | 委屈、示弱、自嘲 |
| 42 | 家人死的时候，我本想随他们一死了之…… | 低沉、缓慢的倾诉 |
| 58 | 不用不用，一会儿，我们就都要死了，这伤有没有都一样。 | 无力、欲言又止 |
| 59 | 嗯，没事儿，和良爷一起死也挺好的，怎么了？良爷。 | 温柔、安抚 |
| 71 | 没事儿，你多吃点好长大。 | 叮嘱、贴耳 |
| 73 | 我的名字是穗，你们叫我穗姐姐就好。 | 平稳、清亮 |
| 33 | 而且我必须要和你一起去。 | 坚定 |
| 41 | 我不能不去，我若是不去，那不如现在就死了。 | 韧劲、决绝 |
| 45 | 最后我们杀了豚妖后，再一起死。 | 认真倾诉 |
| 49 | 哈...良爷，太好了，你终于来了。 | 暖、带笑意 |
| 83 | 杭州，我知道那是很美的地方，白娘娘和许仙在西湖相遇…… | 轻快、有画面感 |

完整列表见 `models/穗穗语音训练集/sui.list`，每行格式是 `路径|名称|语言|文本`，网页下拉框直接读这个文件。

三条实操原则：

1. 参考音频的**情绪要和目标句子接近**，语气不匹配时合成的情绪会"打架"；
2. 参考音频**不要太长**，3 到 10 秒最好，超过 10 秒会拖慢推理还容易截断出错；
3. 参考音频的**文字必须和音频内容逐字一致**，网页会自动带出，自己改文本时要保证只改标点不改字。

### 6.4 三个权重组合怎么选

| 组合 | GPT 权重 | SoVITS 权重 | 特点 | 建议 |
|---|---|---|---|---|
| suisui-e15 + suisui_e8_s184 | `suisui-e15.ckpt` | `suisui_e8_s184.pth` | 作者推荐，语气最贴原声，吐字稳 | 默认用这组 |
| mansui-e10 + mansui_e8_s648 | `mansui-e10.ckpt` | `mansui_e8_s648.pth` | 训练更久，音色更厚，个别句子更清晰 | 上面那组读错字时换这组试试 |
| mansui-e5 + mansui_e4_s324 | `mansui-e5.ckpt` | `mansui_e4_s324.pth` | 训练轮数少，语气起伏大，稳定性差 | 想试不同风格时用 |

同一段文本，三组可以都跑一遍挑最好的，这在 TTS 里叫"抽卡"。网页上切换即可，命令行用 `fix_segments.py` 自动抽。

### 6.5 命令行：整篇配音 + 字幕

`voiceover/make_voiceover.py` 把提词稿拆成 20 段，每段单独选参考音频、语速、停顿，逐段合成并缓存。

```bash
# 1. 生成分段（SPEED_SCALE 是全局语速系数，1.0 是基准，越大越快）
SPEED_SCALE=1.45 python voiceover/make_voiceover.py

# 2. 拼接成片，同时导出 SRT 字幕和 JSON 时间轴
python voiceover/assemble.py --scale 1.45 --name "新年提词配音_47秒版" --srt

# 3. 想压时长就把停顿整体缩一缩（0.8 表示停顿乘 0.8）
python voiceover/assemble.py --scale 1.45 --name "紧凑版" --pause-scale 0.8 --srt

# 4. 导出 MP3 并做响度标准化
ffmpeg -y -i "voiceover/work/紧凑版.wav" -af "loudnorm=I=-16:TP=-1.5:LRA=9" -c:a libmp3lame -b:a 192k 紧凑版.mp3
```

`SPEED_SCALE` 与产物的关系（同一份稿子，20 段）：

| SPEED_SCALE | 成片时长 | 说明 |
|---|---|---|
| 1.18 | 53.9 s | 慢速抒情，最贴近原稿的"语速偏慢" |
| 1.45 | 47.4 s | 自然语速，没有拉伸痕迹 |
| 1.60 | 约 44 s | 偏快，用语音识别回听时个别字已经含糊，不建议 |

`samples/` 里的 40 秒版是把 1.45 档成片整体提速 1.185 倍（atempo，保持音调不变）得到的，原生语速没有这么高。

分段结果有缓存：同一段文本、同一参考音频、同一语速只算一次，改某一段只需重算那一段。缓存放在 `voiceover/work/segments/`，文件名是参数哈希。

### 6.6 抽卡与自动校验

TTS 有个固有问题：同样的输入，换一段参考音频或换一个随机种子，个别字可能读错或含糊。`fix_segments.py` 就是解决这个的：对指定段落批量换参考音频和种子，用 faster-whisper 识别回来和原文比对，自动选相似度最高的一条。

```bash
# 对第 2、3、12 段，用 59、73、49 三句参考音频、种子 42 和 123 各抽一次，挑最准的
python voiceover/fix_segments.py --scale 1.45 --idx 2,3,12 --refs 59,73,49 --seeds 42,123

# 只生成候选、不自动挑（想自己听一遍再决定时用）
python voiceover/gen_candidates.py --scale 1.45 --idx 2,3,12 --refs 59,73,49
python voiceover/asr_candidates.py 1.45 2,3,12
```

`fix_segments.py` 挑出来的结果写到 `voiceover/work/fixed/<scale>_<段号>.wav`，`assemble.py` 会优先用这些修正版。首次运行会下载 faster-whisper 的 `large-v3` 模型（约 3 GB）到 `.cache/whisper/`，CPU 上识别一段 5 秒音频约 15 秒。

如果不想装 faster-whisper，可以跳过这一步，靠人耳听；`requirements.txt` 里这三行是可选依赖：

```
faster-whisper==1.2.1
ctranslate2==4.9.5
av==17.1.0
```

### 6.7 在 Python 里直接调用

```python
import sys
sys.path.insert(0, ".")
import config

config.enter_gpt_sovits()                      # 切目录并注入 import 路径
from GPT_SoVITS.TTS_infer_pack.TTS import TTS

pipe = TTS(config.tts_config())                # 默认加载作者推荐的权重

inputs = {
    "text": "良爷，今天天气真好，我们一起去河边放风筝吧。",
    "text_lang": "zh",
    "ref_audio_path": "models/穗穗语音训练集/59.wav",   # 参考音频决定语气
    "prompt_text": "良爷，你别怕，我不走。",              # 必须和参考音频逐字一致
    "prompt_lang": "zh",
    "top_k": 15,
    "top_p": 1.0,
    "temperature": 1.0,
    "text_split_method": "cut5",
    "batch_size": 1,
    "speed_factor": 1.0,
    "parallel_infer": True,
    "repetition_penalty": 1.35,
    "seed": 42,
}

chunks = [audio for sr, audio in pipe.run(inputs)]
print(sr, chunks[0].shape, chunks[0].dtype)     # 32000 Hz，int16
```

注意 `ref_audio_path` 用相对当前工作目录的路径时，因为 `enter_gpt_sovits()` 已经 chdir 到 `GPT-SoVITS/`，需要写绝对路径或 `../models/...`。最简单是 `os.path.abspath()` 一下。

切换权重：

```python
pipe.init_t2s_weights("GPT_weights_v2/mansui-e10.ckpt")
pipe.init_vits_weights("SoVITS_weights_v2/mansui_e8_s648.pth")
```

## 七、实测性能

测试环境：5 核 AMD EPYC，8 GB 内存，无显卡，torch 2.6.0 CPU，`torch.set_num_threads(4)`。

| 项目 | 数值 |
|---|---|
| 模型加载（含底模） | 13.0 s |
| 进程常驻内存 | 约 3.0 GB |
| 合成 5.12 s 语音（suisui 组） | 8.5 s，实时率 1.7 倍 |
| 合成 4.48 s 语音（mansui 组） | 9.8 s，实时率 2.2 倍 |
| 切换权重 | 约 2 s |
| 整篇 20 段、约 47 s 成片 | 首次约 3 分钟，有缓存后拼接不到 10 秒 |

有 NVIDIA 显卡时把 `GSV_DEVICE` 设为 `cuda`、`GSV_HALF=1`，一般能快 5 到 10 倍。

## 八、常见问题排查

| 现象 | 原因 | 解决 |
|---|---|---|
| `Could not load libtorchcodec` 或 `torchaudio` 加载音频报错 | torch 与 torchaudio 版本不匹配 | 两个都装 2.6.0：`pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu` |
| `ModuleNotFoundError: No module named 'resampy'` | 缺少音频重采样依赖 | `pip install resampy` |
| `FileNotFoundError: .../fast_langdetect` | 语言检测缓存目录不存在 | `mkdir -p GPT-SoVITS/GPT_SoVITS/pretrained_models/fast_langdetect` |
| 启动时报 `TypeError` 或 Gradio 页面 500 | fastapi / starlette 版本比 Gradio 4 新 | `pip install fastapi==0.115.6 starlette==0.41.3 uvicorn==0.32.1` |
| `ValueError: Unsupported version` 或权重加载失败 | GPT-SoVITS 拉成了新版，配置结构变了 | `git -C GPT-SoVITS checkout 6d51ffceafbf240145619af4c92408a6e54b7924` |
| 合成卡住或报参考音频长度错误 | 参考音频超过 10 秒 | 换成 3 到 10 秒的片段，或从训练集里挑 |
| 合成结果含糊、念错字 | 参考音频语气不匹配，或这一抽运气不好 | 换参考音频，固定 `seed` 重抽，或用 `fix_segments.py` 自动挑 |
| 合成结果"卡带"重复吐字 | 重复惩罚偏低 | 把"重复惩罚"调到 1.4 到 1.5 |
| 内存不足被系统杀掉 | 同时跑网页和命令行，或切换权重时的峰值 | 只保留一个进程；关闭其他占用；8 GB 内存是安全线 |
| 底模下载很慢或失败 | Hugging Face 直连不稳 | `HF_ENDPOINT=https://hf-mirror.com bash install.sh`，或手动用 curl 逐个下 |
| 端口被占用 | 9874 已有进程 | `GSV_PORT=9875 bash start.sh`，或 `lsof -i:9874` 找到进程结束掉 |
| 网页打得开但点合成没反应 | 浏览器缓存了旧配置 | 强制刷新，或看终端报错 |
| 合成结果有"电音"感 | 语速设得太高 | 语速不超过 1.4，需要更快就整体提速（见 6.5） |
| 整篇稿子太长，合成出来断句奇怪 | 单次文本过长 | 拆成多段，每段不超过 50 字，按 6.5 的流程拼 |

## 九、配置项

所有路径都可以用环境变量覆盖，改 `config.py` 也可以：

| 变量 | 默认值 | 作用 |
|---|---|---|
| `GPT_SOVITS_DIR` | `./GPT-SoVITS` | 上游框架目录 |
| `MODEL_ROOT` | `./models` | 模型与训练集根目录 |
| `CLIP_DIR` | `./models/穗穗语音训练集` | 参考音频目录 |
| `OUT_DIR` | `./outputs` | 网页合成结果输出目录 |
| `WORK_DIR` | `./voiceover/work` | 配音脚本的工作目录 |
| `ASR_CACHE` | `./.cache/whisper` | faster-whisper 模型缓存 |
| `GSV_DEVICE` | `cpu` | 推理设备，可选 `cpu` / `cuda` / `mps` |
| `GSV_HALF` | `0` | 半精度，显卡上设 `1` 省显存 |
| `GSV_HOST` | `0.0.0.0` | 网页监听地址，只想本机访问就设 `127.0.0.1` |
| `GSV_PORT` | `9874` | 网页端口 |

配音脚本还有三个变量：`SPEED_SCALE`（全局语速系数，见 6.5）、`TARGET_TOTAL`（目标总时长，仅记录用）、`RELEASE_TAG`（安装脚本用的发布版本）。

## 十、模型来源与使用声明

- **框架**：[RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)，MIT 协议。本仓库不修改其源码，只调用推理接口。
- **预训练底模**：[lj1995/GPT-SoVITS](https://huggingface.co/lj1995/GPT-SoVITS)，随框架分发，安装脚本自动下载，未在仓库内二次分发。
- **满穗权重与训练集**：来自第三方分享的 `满穗(GPT-Sovits).zip`，原作者署名"沙特阿拉伯提督"，使用约 100 句语音包训练。原包内的 `AI训练集说明.txt` 一并保留在 `models/` 下。
- **虚拟歌姬模型**：原包里的 `Sovits 4.1`（`config.json` + `G_31200.pth`，534 MB）已作为 Release 的第二个资源 `mansui-sovits4.1.7z` 提供。它属于 so-vits-svc 4.1-Stable，需要另一套代码环境，部署与推理步骤见 [docs/使用教程.md](docs/使用教程.md) 第三章。
- **代码协议**：本仓库的代码（`app.py`、`config.py`、`install.sh`、`voiceover/` 等）采用 **GNU AGPL-3.0** 协议，全文见 `LICENSE`。

  AGPL-3.0 是最强的著佐权协议：任何人分发本仓库代码，或以网络服务的形式对外提供基于本仓库代码的服务，都必须公开其修改后的完整源代码，并保持同样的 AGPL-3.0 授权，不得闭源，也不得改用更宽松的协议。上游 GPT-SoVITS 使用 MIT 协议，MIT 与 AGPL-3.0 兼容，可以合并分发后再以 AGPL-3.0 发布。

  **该协议仅覆盖代码，不覆盖模型权重与训练音频**，权重的使用请遵循原作者的说明。

**使用提醒**：模型权重是基于特定角色语音训练的声音克隆模型，训练音频的权利不属于本仓库。请仅用于个人学习、技术研究等合法用途；不要用于冒充他人、伪造语音、商业发行或任何可能侵害原声权益的场景。把生成的音频公开发布前，请确认你拥有相应授权。

## 十一、参考与致谢

- [GPT-SoVITS 官方仓库](https://github.com/RVC-Boss/GPT-SoVITS)
- [GPT-SoVITS 官方文档](https://github.com/RVC-Boss/GPT-SoVITS/wiki)
- 原包作者"沙特阿拉伯提督"提供的权重、训练集与 `AI训练集说明.txt`
- 原作者的演示视频：<https://www.bilibili.com/video/BV1Cb421a7k4>
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)，用于 6.6 的发音校验
