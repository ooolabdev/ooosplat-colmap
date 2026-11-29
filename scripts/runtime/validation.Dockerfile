# SPDX-License-Identifier: BSD-3-Clause
FROM ubuntu:22.04
ARG UBUNTU_ARCHIVE_MIRROR=archive.ubuntu.com
ARG UBUNTU_SECURITY_MIRROR=security.ubuntu.com
# Keep Ubuntu's signed jammy repositories, including security. Hosted Azure
# runners can use their Ubuntu mirror if the public endpoints time out.
RUN sed -i "s|http://archive\.ubuntu\.com/ubuntu|http://${UBUNTU_ARCHIVE_MIRROR}/ubuntu|g; s|http://security\.ubuntu\.com/ubuntu|http://${UBUNTU_SECURITY_MIRROR}/ubuntu|g" /etc/apt/sources.list \
    && apt-get -o Acquire::Retries=2 -o Acquire::http::Timeout=20 -o APT::Update::Error-Mode=any update \
    && DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=2 -o Acquire::http::Timeout=20 install -y --no-install-recommends \
        python3 python3-pil python3-psutil libstdc++6 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
# No CUDA Toolkit, vcpkg, COLMAP, image libraries, GL/X11 dev packages or GPU.
ENV LANG=C.UTF-8 LC_ALL=C.UTF-8 CUDA_VISIBLE_DEVICES=-1
