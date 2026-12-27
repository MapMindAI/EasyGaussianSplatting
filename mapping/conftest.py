"""Stands in for mapping.triton.clients in the tests: it refuses to import
without the EasyTensorRT submodule, which CI does not check out, and the
tests reach no Triton endpoint."""

import sys
import types

_clients = types.ModuleType("mapping.triton.clients")
for _name in ("FlexGlueMatcher", "GlobalFeatureExtractor", "LightGlueMatcher",
              "LocalFeatureExtractor", "LocalFeatures", "MatchImage"):
    setattr(_clients, _name, type(_name, (), {}))
sys.modules.setdefault("mapping.triton.clients", _clients)
