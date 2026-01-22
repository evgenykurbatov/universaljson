# -*- coding: utf-8 -*-

from setuptools import setup, find_packages


with open('README.md') as f:
    readme = f.read()

with open('LICENSE') as f:
    license = f.read()

import universaljson
version = universaljson.__version__

setup(
    name="Universal JSON",
    version=version,
    description="JSON (de)serialization with support of NumPy, Pandas, PyTorch, TensorFlow, and JAX.",
    long_description=readme,
    author='Evgeny P. Kurbatov',
    author_email='evgeny.p.kurbatov@gmail.com',
    url="https://github.com/evgenykurbatov/universaljson",
    long_description_content_type='text/markdown',
    license=license,
    packages=find_packages(exclude=('examples'))
)
