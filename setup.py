import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open('requirements.txt') as f:
    required = f.read().splitlines()

setuptools.setup(
    name="anomalydetection",
    version="0.1.0",
    author="Marek Wadinger",
    author_email="marekwadinger5506@gmail.com",
    description="A package for detection of anomalies in photovoltaic "
                "energy production.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/MarekWadinger/anomalydetection",
    project_urls={
        "Bug Tracker": "https://github.com/MarekWadinger/"
                       "anomalydetection/issues",
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src"),
    python_requires=">=3.6",
    install_requires=required,
    include_package_data=True
)
