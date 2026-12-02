"""Download the Loughran-McDonald master dictionary used by both reports into
data/raw/lm/LM_MasterDictionary.csv.

The file is the copy bundled in the pysentiment2 package (version 0.1.1, file
pysentiment2/static/LM.csv); the script downloads that wheel with pip (no install),
extracts the file and checks its MD5, so the features match the reports exactly.

Usage: python -m src.final.fetch_lm_dictionary
"""
import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from src.config import LM_DICT_PATH

MD5 = "9e7b2184d6ec0acbc07905ba7ddbd951"


def main():
    if LM_DICT_PATH.exists() and hashlib.md5(LM_DICT_PATH.read_bytes()).hexdigest() == MD5:
        print(f"{LM_DICT_PATH} already present")
        return
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "pip", "download", "pysentiment2==0.1.1", "--no-deps", "-d", tmp, "-q"],
                       check=True)
        wheel = next(Path(tmp).glob("pysentiment2-*.whl"))
        data = zipfile.ZipFile(wheel).read("pysentiment2/static/LM.csv")
    if hashlib.md5(data).hexdigest() != MD5:
        raise SystemExit("downloaded dictionary differs from the one used in the reports")
    LM_DICT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LM_DICT_PATH.write_bytes(data)
    print(f"wrote {LM_DICT_PATH}")


if __name__ == "__main__":
    main()
