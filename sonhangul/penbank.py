"""실제 사람이 스마트펜으로 쓴 획을 글자별로 모은 "글자 은행".

자료: Korean Handwriting Strokes by Jonathan Baudanza (hangul.ink), handwriting by Jo YW,
CC BY-SA 4.0. 획 자료는 저장소에 넣지 않고 처음 쓸 때 내려받는다.

글자마다 어느 획을 쓸지는 data/readable.json 에 미리 골라 두었다. 폰트 34종으로 학습한 판독기에
표본 4만 5천여 개를 읽혀서, 펜 굵기와 기울기를 바꿔도 제대로 읽히는 것만 남긴 목록이다
(scripts/legibility, docs/handwriting-analysis.md). 읽히는 표본이 모자란 글자는 같은 사람이 쓴
읽히는 자모를 모아 만들고, 그것도 다시 읽혀 통과한 것만 넣었다.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from .config import data_root
from .errors import SonError

DATA_URL = (
    "https://huggingface.co/datasets/jbaudanza/korean-handwriting-strokes/resolve/main/data/recordings.parquet"
)
DIGITS_ATTRIBUTION = (
    "digits from Pen-Based Recognition of Handwritten Digits by E. Alpaydin and F. Alimoglu (UCI, doi:10.24432/C5MG6K), CC BY 4.0"
)
ATTRIBUTION = (
    "Korean Handwriting Strokes by Jonathan Baudanza (hangul.ink), handwriting by Jo YW, CC BY-SA 4.0; " + DIGITS_ATTRIBUTION
)
BANK_VERSION = 5
CHOICES = Path(__file__).parent / "data" / "readable.json"


def bank_path() -> Path:
    return data_root() / ".cache" / "penbank" / f"bank_v{BANK_VERSION}.pkl"


def download(target: Path) -> Path:
    if target.is_file() and target.stat().st_size > 1_000_000:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    print("실제 손글씨 획 자료를 내려받는 중 (약 35MB, 처음 한 번만)\n  " + ATTRIBUTION, file=sys.stderr)
    tmp = target.with_suffix(".part")
    last: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(DATA_URL, timeout=300) as resp, open(tmp, "wb") as out:
                while chunk := resp.read(1 << 18):
                    out.write(chunk)
            tmp.replace(target)
            return target
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, OSError) as exc:
            last = exc
        if attempt < 3:
            time.sleep(15 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    raise SonError(f"손글씨 획 자료를 내려받지 못했습니다: {DATA_URL}\n({last})\n잠시 뒤 다시 하거나 직접 받아 {target} 에 두세요.\n"
                   "폰트 글씨체로 쓰려면 --font nanum-pen 을 붙이세요.")


def clean_strokes(raw: list[dict]) -> list[np.ndarray]:
    """펜이 잘못 읽은 점을 버리고 획마다 (N, 3) 배열(x, y, 필압)로 만든다."""
    med = float(np.median(np.concatenate([np.asarray(s["y"], float) for s in raw])))
    out = []
    for s in raw:
        p = np.c_[np.asarray(s["x"], float), np.asarray(s["y"], float) - med, np.asarray(s["force"], float)]
        p = p[np.abs(p[:, 1]) < 3]
        if len(p) < 2:
            continue
        step = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
        p = p[np.r_[True, step < 1.2]]
        if len(p) >= 2:
            out.append(p)
    return out


def _simplify(p: np.ndarray) -> np.ndarray:
    """거의 겹친 점을 솎는다."""
    keep = [0]
    for i in range(1, len(p) - 1):
        if np.hypot(*(p[i, :2] - p[keep[-1], :2])) > 0.02:
            keep.append(i)
    keep.append(len(p) - 1)
    return p[keep]


def assemble(choice: list, lines: dict[int, list[np.ndarray]]) -> dict:
    """목록 한 줄을 획으로 바꾼다. x 는 글자 왼쪽 끝이 0, y 는 줄 가운데가 0 이고 아래가 +, 글자 높이가 약 1."""
    split, *pieces = choice
    out = []
    for rec, a, b, kx, ky, dx, dy in pieces:
        part = lines[rec][a:b]
        force = max(float(np.median(np.concatenate(part)[:, 2])), 1.0)
        out += [_simplify(np.c_[s[:, 0] * kx + dx, s[:, 1] * ky + dy, s[:, 2] / force]).astype(np.float32) for s in part]
    return {"strokes": out, "split": tuple(split) if split else None}


def make_bank(parquet: Path) -> dict:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SonError(
            "실제 손글씨를 쓰려면 pyarrow 가 필요합니다: pip install pyarrow\n"
            "폰트 글씨체로 쓰려면 --font nanum-pen 을 붙이세요."
        ) from exc
    listed = json.loads(CHOICES.read_text(encoding="utf-8"))
    groups = {**listed["glyphs"], **listed["weak"], **listed["marks"]}
    needed = {piece[0] for choices in groups.values() for c in choices for piece in c[1:]}
    table = pq.read_table(parquet, columns=["recording_id", "strokes"], filters=[("recording_id", "in", needed)])
    lines = {row["recording_id"]: clean_strokes(row["strokes"]) for row in table.to_pylist()}
    glyphs = {ch: [assemble(c, lines) for c in choices] for ch, choices in groups.items()}
    return {"version": BANK_VERSION, "attribution": ATTRIBUTION, "glyphs": glyphs, "weak": set(listed["weak"])}


_BANK: dict | None = None


def load_bank() -> dict:
    """은행을 읽는다. 없으면 자료를 내려받아 만든다(처음 한 번)."""
    global _BANK
    if _BANK is not None:
        return _BANK
    path = bank_path()
    if path.is_file():
        with open(path, "rb") as fh:
            _BANK = pickle.load(fh)
        return _BANK
    parquet = download(path.parent / "recordings.parquet")
    print("글자 은행을 만드는 중 (처음 한 번만)", file=sys.stderr)
    bank = make_bank(parquet)
    tmp = path.with_suffix(".part")
    with open(tmp, "wb") as fh:
        pickle.dump(bank, fh, protocol=4)
    tmp.replace(path)
    for old in path.parent.glob("bank_v*.pkl"):  # 예전 판의 은행은 다시 쓰이지 않는다
        if old != path:
            old.unlink(missing_ok=True)
    _BANK = bank
    return bank
