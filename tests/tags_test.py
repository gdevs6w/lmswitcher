import tempfile
from pathlib import Path

from switcher.tags import detect_info


def test_llama_cpp_cuda(tmp: Path) -> None:
    checkout = tmp / "llama.cpp"
    bin_dir = checkout / "build" / "bin"
    bin_dir.mkdir(parents=True)
    (checkout / ".git").mkdir()
    (bin_dir / "llama-server.exe").write_text("", encoding="utf-8")
    for lib in ("ggml-cuda.dll", "ggml-cpu.dll", "ggml-base.dll"):
        (bin_dir / lib).write_text("", encoding="utf-8")
    (bin_dir / "build-info.cpp").write_text(
        'int LLAMA_BUILD_NUMBER = 4723;\nchar const *LLAMA_COMMIT = "abcdef123";\n',
        encoding="utf-8",
    )
    info = detect_info(bin_dir, allow_run=False)
    print("llama:", info)
    tags = info.tags()
    for expected in ("llama.cpp", "win", "cuda", "cpu", "b4723", "abcdef123"):
        assert expected in tags, (expected, tags)
    assert tags.index("cuda") < tags.index("cpu")
    print("llama.cpp cuda ok:", tags)


def test_strata_cmakecache(tmp: Path) -> None:
    checkout = tmp / "strata"
    bin_dir = checkout / "build" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "llama-server").write_text("", encoding="utf-8")
    (bin_dir / "ggml-vulkan.so").write_text("", encoding="utf-8")
    (checkout / "build").mkdir(exist_ok=True)
    (checkout / "build" / "CMakeCache.txt").write_text(
        "LLAMA_BUILD_NUMBER:INTERNAL=99\nLLAMA_BUILD_COMMIT:INTERNAL=deadbeef\n",
        encoding="utf-8",
    )
    info = detect_info(bin_dir, allow_run=False)
    print("strata:", info)
    tags = info.tags()
    for expected in ("strata", "vulkan", "b99", "deadbeef"):
        assert expected in tags, (expected, tags)
    print("strata ok:", tags)


def test_known_fork(tmp: Path) -> None:
    checkout = tmp / "llama.cpp"
    (checkout / "build").mkdir(parents=True)
    (checkout / ".git").mkdir()
    bin_dir = checkout / "build"
    (bin_dir / "llama-server").write_text("", encoding="utf-8")
    # no remote configured -> no fork tag
    info = detect_info(bin_dir, allow_run=False)
    assert info.fork is None
    print("no fork ok:", info.tags())


def test_empty(tmp: Path) -> None:
    empty = tmp / "nothing"
    empty.mkdir(parents=True)
    info = detect_info(empty, allow_run=False)
    assert info.tags() == [], info.tags()
    print("empty ok")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_llama_cpp_cuda(tmp / "a")
        test_strata_cmakecache(tmp / "b")
        test_known_fork(tmp / "c")
        test_empty(tmp / "d")
    print("all ok")
