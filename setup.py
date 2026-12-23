from pathlib import Path


def get_requirements(file_path: str | Path) -> list[str]:
    """Return installable package requirements, skipping blanks, comments, and editable lines."""
    requirements: list[str] = []
    for raw_line in Path(file_path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line == "-e .":
            continue
        requirements.append(line)
    return requirements


if __name__ == "__main__":
    from setuptools import find_packages, setup

    setup(
        name="credit-card-fraud-detection-system",
        version="0.1.0",
        author="ajju1202",
        author_email="ay1202gaming@gmail.com",
        packages=find_packages(exclude=("tests", "tests.*")),
        install_requires=get_requirements("requirements.txt"),
        python_requires=">=3.10",
    )
