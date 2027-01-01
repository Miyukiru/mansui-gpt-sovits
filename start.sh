#!/usr/bin/env bash
# 启动满穗 GPT-SoVITS 语音合成 Web 服务
# 可选环境变量：GSV_PORT（默认 9874）、GSV_HOST（默认 0.0.0.0）、GSV_DEVICE（cpu/cuda）
set -euo pipefail

cd "$(dirname "$0")"

if [ -d .venv ]; then
  # shellcheck disable=SC1091
  . .venv/bin/activate
fi

export GRADIO_ANALYTICS_ENABLED=False
export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1}"
export no_proxy="${no_proxy:-localhost,127.0.0.1}"
export GSV_PORT="${GSV_PORT:-9874}"

exec python app.py
