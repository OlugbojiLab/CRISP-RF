# syntax=docker/dockerfile:1.7

# CRISP-RF v0.1 image. Python 3.11 on Debian bookworm, built for amd64 and
# arm64. The builder compiles any dependency that has no wheel for the target
# architecture (ObsPy has no Linux arm64 wheel) and the runtime stage installs
# only from that wheelhouse.

ARG PYTHON_IMAGE=python:3.11.18-slim-bookworm
ARG PIP_VERSION=26.3.1

FROM ${PYTHON_IMAGE} AS builder

ARG PIP_VERSION
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -r /var/lib/apt/lists/*

WORKDIR /build
COPY constraints.txt /build/constraints.txt
COPY python /build/python

RUN python -m pip install "pip==${PIP_VERSION}" \
 && python -m pip wheel \
      --wheel-dir /wheels \
      --constraint /build/constraints.txt \
      "/build/python[examples,fetch,test]" \
      "jupyterlab==4.7.0"

FROM ${PYTHON_IMAGE}

ARG PIP_VERSION
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

RUN python -m pip install "pip==${PIP_VERSION}"

COPY constraints.txt /opt/crisprf/constraints.txt
COPY --from=builder /wheels /wheels
RUN python -m pip install \
      --ignore-installed \
      --no-index \
      --find-links=/wheels \
      --constraint /opt/crisprf/constraints.txt \
      "crisp-rf[examples,fetch,test]" \
      "jupyterlab==4.7.0" \
 && rm -r /wheels

RUN groupadd --gid 1000 crisprf \
 && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash crisprf

COPY --chown=crisprf:crisprf python/examples /opt/crisprf/examples
COPY --chown=crisprf:crisprf python/tests /opt/crisprf/tests

USER crisprf
WORKDIR /opt/crisprf/examples

EXPOSE 8888

# Jupyter keeps its token: leave IdentityProvider.token at its default so the
# server generates a random token and prints the URL with it in the log.
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.root_dir=/opt/crisprf/examples"]
