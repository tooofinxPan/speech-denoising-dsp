"""Unpack the audio in archives/ into data/ and results/audio/. Run once: python unpack_data.py"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for z in sorted((ROOT / "archives").glob("*.zip")):
    with zipfile.ZipFile(z) as f:
        f.extractall(ROOT)
    print("unpacked", z.name)
