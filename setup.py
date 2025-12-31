from setuptools import setup

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="face-vault",
    version="1.0.0",
    author="Andrei Feraru",
    author_email="feraandrei1@gmail.com",
    description="A powerful, easy-to-use facial recognition framework",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/feraandrei1/face-vault",
    project_urls={
        "Bug Tracker": "https://github.com/feraandrei1/face-vault/issues",
        "Source Code": "https://github.com/feraandrei1/face-vault",
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    packages=["src"],
    package_dir={"src": "src"},
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
        ],
        "gpu": [
            "tensorflow-gpu>=2.9.0",
        ],
    },
)
