"""Wheel-owned native artifacts. Training never builds or reads CUDA source."""
import ctypes
from functools import lru_cache
import importlib
import json
from pathlib import Path


ARTIFACT_DIR = Path(__file__).resolve().parent / '_native'
MANIFEST_SCHEMA = 10
SUPPORTED_EP_SIZES = (2, 4, 8)
SUPPORTED_EXPERT_COUNTS = tuple(range(32, 289, 32))
MAX_WEIGHT_JOBS = 512


def build_info():
    try:
        info = json.loads((ARTIFACT_DIR / 'build_info.json').read_text())
    except OSError as error:
        raise RuntimeError('infiepflow native wheel is missing; run bash build.sh') from error
    if info.get('schema') != MANIFEST_SCHEMA:
        raise RuntimeError('infiepflow wheel has an unsupported manifest; rerun bash build.sh')
    return info


@lru_cache(maxsize=1)
def runtime_environment():
    import torch
    version = ctypes.c_int()
    library = ctypes.CDLL('libnccl.so.2')
    if library.ncclGetVersion(ctypes.byref(version)) != 0 or version.value != 23004:
        raise RuntimeError(f'infiepflow requires NCCL23004, got {version.value}')
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI), nccl=version.value)


def _artifact_path(name, info):
    record = info['artifacts'].get(name)
    if record is None:
        raise RuntimeError(f'infiepflow artifact {name} missing; rerun bash build.sh')
    path = ARTIFACT_DIR / record['binary']
    if not path.is_file():
        raise RuntimeError(f'infiepflow artifact {path} missing; rerun bash build.sh')
    return path


def prebuilt_path(name):
    return _artifact_path(name, build_info())


def load_extension(name):
    info = build_info()
    _artifact_path(name, info)
    if info['environment'] != runtime_environment():
        raise RuntimeError('infiepflow wheel ABI/runtime differs from its build; rebuild in the target environment')
    return importlib.import_module('infiepflow._native.' + name)
