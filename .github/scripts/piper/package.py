import hashlib
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path


def bundle_chinese_resources(folder):
    # This archive contains executable config.py. Verify it before extraction.
    archive = Path("build/g2pw.tar.gz")
    urllib.request.urlretrieve(
        "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/"
        "cf3533f1a4e0001eba5f21908b67cbe91860e2a5/zh/zh_CN/_resources/g2pw.tar.gz",
        archive,
    )
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "252c6f561c11014fbb243d70aec993a816d82109887b91edcda0261ab9967060":
        raise RuntimeError("Unexpected G2PW archive checksum")
    with tarfile.open(archive) as model:
        model.extractall(folder / "g2pW", filter="data")

    # G2PW loads BertTokenizer from 'bert-base-chinese' relative to the CLI working directory.
    tokenizer = folder / "bert-base-chinese"
    tokenizer.mkdir()
    for name in ("vocab.txt", "tokenizer_config.json"):
        urllib.request.urlretrieve(
            "https://huggingface.co/bert-base-chinese/resolve/"
            f"8f23c25b06e129b6c986331a13d8d025a92cf0ea/{name}", tokenizer / name,
        )


def main():
    platform_name = sys.argv[1]
    windows = platform.system() == "Windows"
    executable_name = "piper.exe" if windows else "piper"
    root = Path("piper-package")
    executable_dir = root / "piper" / "engine-1.9.2"
    subprocess.run(
        [
            sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir",
            "--name", "piper", "--collect-all", "piper_tts",
            # Piper locates g2pw via find_spec and loads the lookup tables at runtime.
            "--hidden-import", "g2pw", "--collect-data", "g2pw",
            "--collect-data", "unicode_rbnf",
            "--hidden-import", "transformers.models.bert.tokenization_bert",
            # OpenJTalk uses its own dictionary and loads Sudachi's core dictionary dynamically.
            "--collect-all", "pyopenjtalk", "--collect-data", "sudachipy",
            "--hidden-import", "sudachidict_core", "--collect-data", "sudachidict_core",
            "--copy-metadata", "pyopenjtalk-plus", "--copy-metadata", "sudachipy",
            "--copy-metadata", "sudachidict-core",
            "--copy-metadata", "piper-tts", str(Path(__file__).with_name("cli.py")),
        ],
        check=True,
    )
    shutil.copytree("dist/piper", executable_dir)
    if not (executable_dir / executable_name).is_file():
        raise RuntimeError("Packaged Piper executable is missing")
    bundle_chinese_resources(executable_dir / "_internal" / "piper_tts")
    shutil.make_archive(f"piper-1.9.2-{platform_name}", "zip", root)


if __name__ == "__main__":
    main()
