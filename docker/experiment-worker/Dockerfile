# ARC experiment worker image definition.
#
# This file is not built or pulled by tests or the application.
# The base reference is the immutable digest below. The tag is a label for
# that same local image and is not a substitute for the digest.
# python:3.11.17-slim-bookworm
# sha256:eb769d88622468aea09986df8172151981bf6622b5eec58dc38301e20673ff84
#
# Before a reviewed build, place Linux amd64 wheels in
# docker/experiment-worker/wheelhouse. The build does not use the network
# and does not accept win_amd64 wheels. From the repository root, with that
# base already present locally:
#   docker build -f docker/experiment-worker/Dockerfile -t arc-experiment-worker:py3.11.17-1 .
# Then record the built image id and configure the backend with
# arc-experiment-worker@sha256:<that id>. Do not use :latest.
#
# The image installs the lexical-retrieval dependency closure only.
# sentence-transformers and torch are omitted, so dense and rerank modes
# stay unavailable. Source is not copied into the image. At runtime the
# supervisor mounts agents, retrieval, evaluation, and embeddings read-only,
# mounts datasets read-only, and mounts only the run directory writable.
# It does not copy .env, the repository root, or the Docker socket.
# Windows path mapping into this image has not been verified.

FROM python:3.11.17-slim-bookworm@sha256:eb769d88622468aea09986df8172151981bf6622b5eec58dc38301e20673ff84

RUN groupadd --gid 10001 arcworker \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin arcworker

WORKDIR /opt/arc
COPY docker/experiment-worker/requirements.txt /tmp/arc-worker-requirements.txt
COPY docker/experiment-worker/wheelhouse/ /tmp/wheelhouse/
RUN pip install --no-cache-dir --no-index --find-links=/tmp/wheelhouse -r /tmp/arc-worker-requirements.txt \
    && rm -rf /tmp/arc-worker-requirements.txt /tmp/wheelhouse

USER 10001:10001
