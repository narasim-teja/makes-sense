# GCC for OpenRISC 1000, whose output aeon.openrisc translates for the AEON R2 (aeon.gcc). The base image and the packages are pinned:
# another compiler gives another program. If Debian no longer serves a version, the build stops; snapshot.debian.org keeps them all.
FROM debian:trixie@sha256:3cda3ca472ce45507a5109c6a3907093e24d9ae67d55954c9a07a45665dafba2
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends \
        gcc-or1k-elf=14.2.0-19+1.0.10+b1 binutils-or1k-elf=2.44-3+1.0.13+b1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
