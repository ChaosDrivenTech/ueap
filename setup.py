"""
UEAP - Unified Edge Anomaly Platform

A parametric real-time anomaly detection engine for industrial process
monitoring and work-zone traffic safety. One algorithm, two markets.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="ueap",
    version="2.0.0",
    description="Unified Edge Anomaly Platform - real-time parametric anomaly detection engine",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Chaos Driven Technologies",
    author_email="contact@chaosdriven.tech",
    url="https://github.com/chaos-driven/ueap",
    project_urls={
        "Documentation": "https://github.com/chaos-driven/ueap#readme",
        "Bug Tracker": "https://github.com/chaos-driven/ueap/issues",
        "Source": "https://github.com/chaos-driven/ueap",
        "Organization": "https://chaosdriven.tech",
    },
    license="MIT",
    packages=find_packages(include=["ueap", "ueap.*"]),
    package_data={
        "ueap": ["config/*.yaml"],
    },
    python_requires=">=3.9",
    install_requires=[
        "fastapi>=0.100.0",
        "uvicorn>=0.22.0",
        "pydantic>=2.0.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "httpx>=0.24.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "ueap-server=ueap.api.server:app",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Manufacturing",
        "License :: OSI Approved :: MIT License",
        "Natural Language :: English",
        "Operating System :: OS Independent",
        "Programming Language :: Python",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: System :: Monitoring",
    ],
    keywords=[
        "anomaly detection",
        "real-time detection",
        "industrial monitoring",
        "traffic safety",
        "edge computing",
        "time-series analysis",
        "latency-critical",
        "parametric model",
    ],
)
