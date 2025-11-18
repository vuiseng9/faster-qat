# syntax=docker/dockerfile:1.7
FROM nvcr.io/nvidia/nemo:25.07
SHELL ["/bin/bash", "-lc"]
USER root

# --- Configurable args ---
ARG TE_WHEEL_URL="https://huggingface.co/vuiseng9/te-wheel/resolve/main/unofficial/251115_a/transformer_engine-2.5.0%2Bc2056e01-cp312-cp312-linux_x86_64.whl"
ARG TRTMO_COMMIT="615f3c01f162924859c9ab6ee7175305b8ae1ffd"
ARG MEGATRON_REF="core_v0.13.1+nvfp4"
ARG NEMO_BRANCH="r2.4.0+nv4f_mx8b"

# Hardcode Python 3.12 site-packages path
ENV PY_SITE="/usr/local/lib/python3.12/dist-packages"

# --- System deps ---
RUN set -euo pipefail \
    && apt-get update -y \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git ca-certificates ffmpeg tree graphviz \
    && rm -rf /var/lib/apt/lists/*

# --- Transformer Engine wheel install ---
ENV PIP_NO_CACHE_DIR=1
RUN python3 -m pip install --no-cache-dir "${TE_WHEEL_URL}"

# --- Replace Megatron-LM under /opt with your fork/branch ---
WORKDIR /opt
RUN set -euo pipefail \
    && if [ -d "megatron-lm" ]; then mv megatron-lm "old.megatron-lm"; fi \
    && git clone https://github.com/vuiseng9/megatron-lm \
    && cd megatron-lm \
    && git fetch --all --tags \
    && git checkout "${MEGATRON_REF}" \
    && python3 -m pip install --no-build-isolation --no-cache-dir .

# --- Swap in TRT Model Optimizer's modelopt into site-packages ---
RUN set -euo pipefail \
    && cd "${PY_SITE}" \
    && if [ -d "modelopt" ]; then mv modelopt "old.modelopt"; fi \
    && git clone https://github.com/NVIDIA/TensorRT-Model-Optimizer.git trtmo \
    && cd trtmo \
    && git checkout "${TRTMO_COMMIT}" \
    && mv "${PY_SITE}/trtmo/modelopt" "${PY_SITE}/" \
    && rm -rf "${PY_SITE}/trtmo"

# --- Pull Qwen-8B quantized fine tuning script from fork ---
WORKDIR /opt/NeMo
RUN git remote add fork https://github.com/vuiseng9/NeMo \
    && git fetch fork \
    && git checkout "${NEMO_BRANCH}"

WORKDIR /workspace
