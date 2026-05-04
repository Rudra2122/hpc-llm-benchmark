from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name="omp_preprocess",
    ext_modules=[
        CppExtension(
            "omp_preprocess",
            ["omp_preprocess.cpp"],
            extra_compile_args=["-fopenmp", "-O3"],
            extra_link_args=["-fopenmp"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
