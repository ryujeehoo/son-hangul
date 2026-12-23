"""원본을 글자 단위로 나누기: $SON_WORK/hf/recordings.parquet → built.pkl"""
import os
import pickle
from pathlib import Path

from sonhangul.strokesplit import build

if __name__ == "__main__":
    work = Path(os.environ.get("SON_WORK", "work"))
    with open(work / "built.pkl", "wb") as fh:
        pickle.dump(build(work / "hf" / "recordings.parquet"), fh)
