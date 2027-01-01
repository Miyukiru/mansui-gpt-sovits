#!/usr/bin/env bash
# 满穗 GPT-SoVITS v2 一键安装脚本
#
# 用法：
#   bash install.sh                                          # CPU 版（默认）
#   TORCH_INDEX=https://download.pytorch.org/whl/cu121 bash install.sh   # NVIDIA GPU 版
#   GH_TOKEN=xxx bash install.sh                             # 仓库为私有时需要带令牌下载发布包
#
# 可用环境变量：
#   PYTHON_BIN   解释器，默认 python3（建议 3.10 / 3.11）
#   TORCH_INDEX  PyTorch 轮子源，默认 CPU 版
#   HF_ENDPOINT  底模下载源，国内可设为 https://hf-mirror.com
#   RELEASE_TAG  发布包版本，默认 v1.0
set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(pwd)"

REPO_SLUG="${REPO_SLUG:-Miyukiru/mansui-gpt-sovits}"
RELEASE_TAG="${RELEASE_TAG:-v1.0}"
ASSET_NAME="${ASSET_NAME:-mansui-voice-v2.zip}"
GSV_REPO="${GSV_REPO:-https://github.com/RVC-Boss/GPT-SoVITS.git}"
GSV_COMMIT="${GSV_COMMIT:-6d51ffceafbf240145619af4c92408a6e54b7924}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

CURL_AUTH=()
if [ -n "${GH_TOKEN:-}" ]; then
  CURL_AUTH=(-H "Authorization: Bearer ${GH_TOKEN}")
fi

step() { printf '\n==> %s\n' "$1"; }

step "检查基础工具"
for cmd in git curl unzip; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "缺少命令：$cmd，请先安装"; exit 1; }
done
command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "缺少 Python 解释器：$PYTHON_BIN"; exit 1; }
PYVER="$($PYTHON_BIN -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "Python $PYVER  ($(command -v "$PYTHON_BIN"))"
case "$PYVER" in
  3.10|3.11) ;;
  *) echo "警告：GPT-SoVITS 官方验证过的版本是 3.10，当前为 $PYVER，如遇依赖问题请改用 3.10" ;;
esac

step "创建虚拟环境 .venv"
if [ ! -d .venv ]; then
  "$PYTHON_BIN" -m venv .venv
fi
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install -q -U pip wheel setuptools

step "安装 PyTorch（${TORCH_INDEX}）"
pip install -q torch torchaudio --index-url "$TORCH_INDEX"

step "安装其余依赖（requirements.txt）"
pip install -q -r requirements.txt

step "获取 GPT-SoVITS 框架"
if [ ! -d GPT-SoVITS/.git ]; then
  git clone --filter=blob:none "$GSV_REPO" GPT-SoVITS
fi
if ! git -C GPT-SoVITS checkout -q "$GSV_COMMIT" 2>/dev/null; then
  echo "提示：无法检出提交 $GSV_COMMIT，改用仓库默认分支"
  git -C GPT-SoVITS checkout -q main 2>/dev/null || true
fi
git -C GPT-SoVITS log -1 --format='框架版本：%h %ad %s' --date=short

step "下载预训练底模（约 1.2 GB）"
BASE_DIR="GPT-SoVITS/GPT_SoVITS/pretrained_models"
mkdir -p "$BASE_DIR/chinese-hubert-base" \
         "$BASE_DIR/chinese-roberta-wwm-ext-large" \
         "$BASE_DIR/gsv-v2final-pretrained" \
         "$BASE_DIR/fast_langdetect"

fetch_base() {
  local rel="$1" out="$BASE_DIR/$1"
  if [ -s "$out" ]; then
    echo "已存在，跳过：$rel"
    return
  fi
  mkdir -p "$(dirname "$out")"
  echo "下载：$rel"
  curl -fSL --retry 3 --retry-delay 2 -o "$out" "$HF_ENDPOINT/lj1995/GPT-SoVITS/resolve/main/$rel"
}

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
  fetch_base "$f"
done

step "下载满穗模型权重与训练集（约 740 MB）"
if [ ! -d "models/穗穗语音训练集" ] || [ ! -d "GPT-SoVITS/GPT_weights_v2" ]; then
  curl -fSL --retry 3 --retry-delay 2 "${CURL_AUTH[@]}" \
    -o "$ASSET_NAME" \
    "https://github.com/$REPO_SLUG/releases/download/$RELEASE_TAG/$ASSET_NAME"
  rm -rf .tmp_release
  unzip -q -o "$ASSET_NAME" -d .tmp_release
  mkdir -p models
  rm -rf GPT-SoVITS/GPT_weights_v2 GPT-SoVITS/SoVITS_weights_v2
  mv .tmp_release/mansui-voice-v2/GPT_weights_v2 GPT-SoVITS/
  mv .tmp_release/mansui-voice-v2/SoVITS_weights_v2 GPT-SoVITS/
  mv .tmp_release/mansui-voice-v2/穗穗语音训练集 models/
  mv .tmp_release/mansui-voice-v2/AI训练集说明.txt models/
  rm -rf .tmp_release "$ASSET_NAME"
else
  echo "已存在，跳过"
fi

step "检查安装结果"
mkdir -p outputs voiceover/work .cache/whisper
MISSING=0
for f in \
  GPT-SoVITS/GPT_weights_v2/suisui-e15.ckpt \
  GPT-SoVITS/GPT_weights_v2/mansui-e10.ckpt \
  GPT-SoVITS/GPT_weights_v2/mansui-e5.ckpt \
  GPT-SoVITS/SoVITS_weights_v2/suisui_e8_s184.pth \
  GPT-SoVITS/SoVITS_weights_v2/mansui_e8_s648.pth \
  GPT-SoVITS/SoVITS_weights_v2/mansui_e4_s324.pth \
  GPT-SoVITS/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth \
  models/穗穗语音训练集/sui.list ; do
  if [ -s "$f" ]; then
    printf '  OK   %s\n' "$f"
  else
    printf '  缺失 %s\n' "$f"
    MISSING=1
  fi
done
echo "参考音频数量：$(ls models/穗穗语音训练集/*.wav 2>/dev/null | wc -l)"

if [ "$MISSING" -ne 0 ]; then
  echo "安装未完成，请检查上面的缺失项"
  exit 1
fi

cat <<'EOT'

安装完成。启动服务：

    bash start.sh

然后浏览器打开 http://127.0.0.1:9874
EOT
