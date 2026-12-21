#!/usr/bin/env bash

set -e

mkdir -p /tmp/installers
pushd /tmp/installers

# https://exiftool.org/index.html. exiftool.org and SourceForge drop old releases;
# the GitHub mirror keeps every release tag.
EXIFTOOL_VERSION=13.59
wget -O exiftool-${EXIFTOOL_VERSION}.tar.gz https://github.com/exiftool/exiftool/archive/refs/tags/${EXIFTOOL_VERSION}.tar.gz
gzip -dc exiftool-${EXIFTOOL_VERSION}.tar.gz | tar -xf -
cd exiftool-${EXIFTOOL_VERSION}
perl Makefile.PL
make test
make install

popd
