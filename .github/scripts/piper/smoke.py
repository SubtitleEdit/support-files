import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import wave
import zipfile
from pathlib import Path


MODEL = "ur_PK-fasih-medium.onnx"
VOICES = "https://huggingface.co/rhasspy/piper-voices/resolve/890beba2eedb4aa016bdea94cd4f8b0b47dfd359"
FASIH = f"{VOICES}/ur/ur_PK/fasih/medium/{MODEL}"
LEGACY = "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_windows_amd64.zip"


def synthesize(executable, folder, model, text):
    # Piper uses urllib directly for G2PW, outside Hugging Face's offline mode.
    # Only restrict the child process so the test can still fetch its voice fixtures.
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HOME": str(folder / "empty-hf-cache")}
    for key in ("http_proxy", "https_proxy", "no_proxy"):
        value = "" if key == "no_proxy" else "http://127.0.0.1:1"
        env[key] = env[key.upper()] = value
    return subprocess.run(
        [str(executable), "-m", model, "-c", model + ".json", "-f", str(folder / "test output.wav")],
        cwd=folder,
        input=text.encode("utf-8"),
        capture_output=True,
        timeout=90,
        env=env,
    )


def verify_audio(executable, folder, model, text):
    result = synthesize(executable, folder, model, text)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    output = folder / "test output.wav"
    with wave.open(str(output)) as audio:
        assert audio.getframerate() == 22050 and audio.getnframes() >= 11025
        samples = audio.readframes(audio.getnframes())
        assert any(samples)
        print(f"{model}: {audio.getnframes()} frames at {audio.getframerate()} Hz", flush=True)
    output.unlink()


def verify_resources(archive):
    # Both languages must work without a first-run download or pre-existing cache.
    with zipfile.ZipFile(archive) as package:
        for resource in (
            "piper_tts/espeak-ng-data/phontab",
            "pyopenjtalk/dictionary/sys.dic", "sudachidict_core/resources/system.dic",
            "piper_tts/g2pW/g2pw.onnx", "piper_tts/g2pW/config.py",
            "piper_tts/g2pW/MONOPHONIC_CHARS.txt", "piper_tts/g2pW/POLYPHONIC_CHARS.txt",
            "piper_tts/bert-base-chinese/vocab.txt",
            "piper_tts/bert-base-chinese/tokenizer_config.json",
        ):
            path = "piper/engine-1.9.2/_internal/" + resource
            if path not in package.namelist() or not package.getinfo(path).file_size:
                raise RuntimeError(f"Missing bundled pronunciation resource: {resource}")


def main():
    archive = Path(sys.argv[1]).resolve()
    print(f"{archive.name}: {archive.stat().st_size:,} bytes", flush=True)
    verify_resources(archive)
    install = Path("smoke test é").resolve()
    folder = install / "piper"
    folder.mkdir(parents=True)
    windows = os.name == "nt"
    executable_name = "piper.exe" if windows else "piper"
    if windows:
        urllib.request.urlretrieve(LEGACY, install / "legacy.zip")
        with zipfile.ZipFile(install / "legacy.zip") as legacy:
            legacy.extractall(install)

    urllib.request.urlretrieve(FASIH, folder / MODEL)
    urllib.request.urlretrieve(FASIH + ".json", folder / (MODEL + ".json"))
    config = folder / (MODEL + ".json")
    model_digest = hashlib.sha256((folder / MODEL).read_bytes()).hexdigest()
    config_bytes = config.read_bytes()
    text = "یہ ایک سادہ جملہ ہے۔"
    if windows:
        result = synthesize(folder / executable_name, folder, MODEL, text)
        if result.returncode == 0 or b"is not a single codepoint" not in result.stderr:
            raise RuntimeError(f"Unexpected legacy Piper result: {result.returncode} {result.stderr!r}")

        print(f"Legacy Windows Piper failed as expected: {result.stderr!r}", flush=True)

    shutil.unpack_archive(archive, install)
    executable = folder / "engine-1.9.2" / executable_name
    if not windows:
        executable.chmod(0o755)
    assert hashlib.sha256((folder / MODEL).read_bytes()).hexdigest() == model_digest
    assert config.read_bytes() == config_bytes
    verify_audio(executable, folder, MODEL, text)
    english = "en_US-lessac-medium.onnx"
    for suffix in ("", ".json"):
        urllib.request.urlretrieve(f"{VOICES}/en/en_US/lessac/medium/{english}{suffix}", folder / (english + suffix))
    verify_audio(executable, folder, english, "This is a test.")

    japanese = "ja_JP-kokoro-medium.onnx"
    for suffix in ("", ".json"):
        urllib.request.urlretrieve(f"{VOICES}/ja/ja_JP/kokoro/medium/{japanese}{suffix}", folder / (japanese + suffix))
    japanese_config = (folder / (japanese + ".json")).read_text(encoding="utf-8")
    assert json.loads(japanese_config)["phoneme_type"] == "japanese"
    # Standalone 風 triggers OpenJTalk's Sudachi reading correction.
    verify_audio(executable, folder, japanese, "今日は東京で強い風が吹いています。")

    chinese = "zh_CN-chaowen-medium.onnx"
    for suffix in ("", ".json"):
        urllib.request.urlretrieve(f"{VOICES}/zh/zh_CN/chaowen/medium/{chinese}{suffix}", folder / (chinese + suffix))
    chinese_config = (folder / (chinese + ".json")).read_text(encoding="utf-8")
    assert json.loads(chinese_config)["phoneme_type"] == "pinyin"
    verify_audio(executable, folder, chinese, "今天是12月，银行开门了。")


if __name__ == "__main__":
    main()
