"""Build the native operators into one wheel."""
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / 'csrc'


native_spec = importlib.util.spec_from_file_location('native', ROOT / 'infiepflow/native.py')
native = importlib.util.module_from_spec(native_spec)
native_spec.loader.exec_module(native)


def source_dependencies(source):
    dependencies, pending = set(), [source]
    while pending:
        path = pending.pop().resolve()
        if path in dependencies:
            continue
        dependencies.add(path)
        for include in re.findall(rb'^\s*#\s*include\s*"([^"\n]+)"', path.read_bytes(), re.M):
            header = (path.parent / include.decode()).resolve()
            if header.is_file():
                pending.append(header)
    return sorted(dependencies)


class NativeBuild(BuildExtension):
    def build_extensions(self):
        target = Path(self.build_lib) / 'infiepflow/_native'
        target.mkdir(parents=True, exist_ok=True)
        binary = target / 'libinfiepflow_grouped_gemm.so'
        subprocess.run([os.environ.get('CXX', 'g++'), '-shared', '-fPIC', '-O3', '-std=c++17',
            str(SOURCE_DIR / 'gemm/grouped_gemm.cpp'), '-I' + str(Path(CUDA_HOME) / 'include'),
            '-L' + str(Path(CUDA_HOME) / 'lib64'), '-lcublasLt', '-lcudart', '-pthread',
            '-Wl,-rpath,' + str(Path(CUDA_HOME) / 'lib64'), '-Wl,-soname,libinfiepflow_grouped_gemm.so', '-o', str(binary)], check=True)
        for extension in self.extensions:
            if extension.name == 'infiepflow._native.infiepflow_gemm_bridge':
                extension.extra_objects = [str(binary.resolve())]
                extension.extra_link_args += ['-Wl,-rpath,$ORIGIN']
        super().build_extensions()
        records = {'infiepflow_grouped_gemm': dict(binary=binary.name)}
        for extension in self.extensions:
            name = extension.name.rsplit('.', 1)[-1]
            path = Path(self.get_ext_fullpath(extension.name))
            records[name] = dict(binary=path.name)
        (target / 'build_info.json').write_text(json.dumps(dict(schema=native.MANIFEST_SCHEMA,
            environment=native.runtime_environment(), artifacts=records), indent=2) + '\n')


def main():
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0')
    nccl = Path(os.environ.get('EP_NCCL_ROOT_DIR', '/opt/nccl-2.30.4'))

    def extension(name, source, *, cxx=(), nvcc=(), link_nccl=False):
        source = SOURCE_DIR / source
        includes, links = [], []
        if link_nccl:
            includes.append(str(nccl / 'include'))
            links += ['-L' + str(nccl / 'lib'), '-lnccl', '-Wl,-rpath,' + str(nccl / 'lib')]
        dependencies = [str(path) for path in source_dependencies(source)]
        dependencies.append(str(ROOT / 'setup.py'))
        return CUDAExtension('infiepflow._native.' + name, sources=[str(source)], include_dirs=includes,
                             depends=dependencies, extra_compile_args={'cxx': list(cxx), 'nvcc': list(nvcc)},
                             extra_link_args=links)

    overlap_flags = ('-O3', '-lineinfo', '-Xcompiler=-fvisibility=hidden')
    hopper_flags = ('-O3', '-std=c++17', '-gencode=arch=compute_90,code=sm_90',
                    '-Xcompiler=-fvisibility=hidden')
    extensions = [
        extension('infiepflow_storage', 'common/registered_storage.cpp', cxx=('-O2',), link_nccl=True),
        extension('infiepflow_gemm_bridge', 'gemm/tensor_bridge.cpp', cxx=('-O3',)),
        extension('weight_schedule', 'overlap/schedule.cu', cxx=('-O3',), nvcc=overlap_flags),
        extension('weight_copy', 'overlap/runtime.cu', cxx=('-O3',), nvcc=overlap_flags, link_nccl=True),
        extension('planner', 'planner/planner.cu', nvcc=hopper_flags, link_nccl=True),
        extension('grad_reduce', 'grad_reduce/intranode.cu', link_nccl=True,
                  nvcc=(*hopper_flags, '-lineinfo', '--ptxas-options=-v')),
    ]

    setup(name='infiepflow-moe', version='0.5.0', description='Online single-node expert-parallel load balancing',
          packages=find_packages(include=['infiepflow', 'infiepflow.*']), python_requires='>=3.10',
          package_data={'infiepflow._native': ['*.so', '*.json']}, install_requires=['torch>=2.10', 'numpy'],
          options={'build': {'build_base': 'build/infiepflow/native'}},
          ext_modules=extensions, cmdclass={'build_ext': NativeBuild})


if __name__ == '__main__':
    main()
