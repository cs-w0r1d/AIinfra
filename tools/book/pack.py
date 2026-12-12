"""Package the published course and sources, with a CRC and byte-for-byte check."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "AIinfra-56days.zip"
PATTERNS = (
    ".gitignore", "README.md", "AIinfra-56days.pdf", "AIinfra-pictures.pdf", "course.html",
    "assets/*.svg", "assets/*.png", "docs/*.md", "results/*.json",
    "labs/*.py", "starters/*.py", "gpu_labs/*.py", "labs/*.cu", "tests/*.py", "challenge/*.py", "tools/*.py",
    "tools/book/*.py", "tools/book/*.md", "tools/book/*.css", "tools/book/*.html",
    "tools/book/*.js", "tools/book/calc", "tools/book/script", "tools/book/template",
    "tools/book/trace", "tools/book/pictures.json",
)


def main():
    files = {}
    for pattern in PATTERNS:
        paths = sorted(ROOT.glob(pattern))
        if not paths:
            raise FileNotFoundError(pattern)
        for path in paths:
            if not path.is_file() or path.resolve() != path:
                raise ValueError(f"Expected a regular course file: {path}")
            files["AIinfra/" + path.relative_to(ROOT).as_posix()] = path
    with TemporaryDirectory(dir=ROOT) as tmp:
        archive = Path(tmp) / TARGET.name
        with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=9) as out:
            for name, path in sorted(files.items()):
                out.write(path, name)
        with ZipFile(archive) as check:
            if check.namelist() != sorted(files):
                raise ValueError("Unexpected archive contents")
            for name, path in files.items():
                if check.read(name) != path.read_bytes():
                    raise ValueError(f"File changed during packaging: {path}")
        archive.replace(TARGET)
    print(f"{TARGET.name} · {len(files)} files · {TARGET.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
