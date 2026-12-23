"""숫자 표본(sonhangul/data/digits.json)을 다시 만든다.

자료: Pen-Based Recognition of Handwritten Digits (E. Alpaydin, F. Alimoglu, 1996), UCI Machine Learning Repository,
https://doi.org/10.24432/C5MG6K, CC BY 4.0. 44명이 태블릿에 펜으로 쓴 숫자의 획이다.

숫자끼리 버릇이 섞이지 않게 한 사람(9번) 것만 쓴다. 7 에 가로줄을 긋지 않고 1 에 밑줄이 없어 한국에서 쓰는 모양과 같다.
모양이 튀는 표본을 빼고, 날짜·금액 같은 글 속에서 판독기가 늘 맞게 읽은 것만 남긴다.

    python scripts/build_digits.py 받은파일.zip
"""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

from sonhangul import proof, realhand
from sonhangul.render import HandStyle, Paragraph, layout_text

WRITER = "9"
HEIGHT = 0.66  # 한글 높이의 배수
KEEP = 12
STEP = 0.03
# 폭/높이의 범위. 벗어난 표본은 옆으로 퍼졌거나 다른 숫자로 보인다. '1' 은 머리가 크면 7 처럼 보인다.
WIDTH = {"0": (.5, .75), "1": (.12, .40), "2": (.55, .95), "3": (.45, .8), "4": (.45, .8), "5": (.5, .95),
         "6": (.4, .72), "7": (.45, .8), "8": (.35, .65), "9": (.4, .72)}
SKIP: dict[str, tuple[int, ...]] = {"4": (12, 23), "5": (12, 16), "7": (2, 4, 21), "8": (13,)}  # 판독기는 읽지만 눈으로 보아 뭉쳤거나 다른 숫자와 헷갈리는 표본
STROKES = {"4": 2, "5": 2}  # 나머지는 한 획
TEXTS = ["2026년 {d}월", "제{d}회 행사", "{a}{d}일 오후", "{d}{a}만원", "{a}{d}{b}호", "{d}주년 기념", "{b}{a}{d}명", "010{d}{a}{b}"]
ZERO = ["2026년 {a}0월", "제{a}0회 행사", "{a}0일 오후", "{a}0만원", "{a}0{b}호", "{a}0주년 기념", "{b}{a}0명", "010{a}0{b}"]  # 0 은 맨 앞에 오지 않는다


def load(path: str) -> dict[str, list[list[np.ndarray]]]:
    raw = zipfile.ZipFile(path).read("pendigits-orig.tra.Z")
    text = subprocess.run(["gzip", "-dc"], input=raw, capture_output=True, check=True).stdout.decode("ascii", "replace")
    out: dict[str, list[list[np.ndarray]]] = {}
    for block in text.split(".SEGMENT")[1:]:
        digit = block.split('"')[1]
        if block.split(".COMMENT")[1].split()[1] != WRITER:
            continue
        strokes = []
        for part in block.split(".PEN_DOWN")[1:]:
            xy = np.array([l.split() for l in part.split(".PEN_UP")[0].strip().splitlines()], float)
            strokes.append(xy * (1, -1))
        out.setdefault(digit, []).append(strokes)
    return out


def tidy_up(strokes: list[np.ndarray]) -> list[np.ndarray]:
    """높이를 맞추고 가운데를 0 에 둔다. 태블릿 눈금의 계단만 없애고 모양은 그대로 둔다."""
    pts = np.concatenate(strokes)
    lo, hi = pts.min(0), pts.max(0)
    k = HEIGHT / (hi[1] - lo[1])
    out = []
    for s in strokes:
        s = s[np.r_[True, np.abs(np.diff(s, axis=0)).sum(1) > 0]]
        q = np.pad(s, ((2, 2), (0, 0)), mode="edge")
        q = np.stack([np.convolve(q[:, i], [.1, .2, .4, .2, .1], "valid") for i in (0, 1)], 1) if len(s) > 4 else s.copy()
        q[0], q[-1] = s[0], s[-1]
        q = (q - (lo[0], (lo[1] + hi[1]) / 2)) * k
        kept = [q[0]]  # 촘촘한 점을 솎는다. 그릴 때 곡선으로 다시 잇는다.
        for p in q[1:-1]:
            if np.hypot(*(p - kept[-1])) >= STEP:
                kept.append(p)
        out.append(np.array([*kept, q[-1]]))
    return out


def shaped(digit: str, strokes: list[np.ndarray]) -> bool:
    w, h = np.ptp(np.concatenate(strokes), axis=0)
    lo, hi = WIDTH[digit]
    return len(strokes) == STROKES.get(digit, 1) and lo <= w / h <= hi


def misses(digit: str, sample, pool, rng) -> int:
    """글 속에 넣어 읽혔을 때 이 숫자가 틀린 횟수. 폰트로 써도 틀리는 자리는 세지 않는다."""
    wrap = lambda s: {"strokes": [np.c_[q, np.ones(len(q))] for q in s], "split": None}
    glyphs = {k: [wrap(s) for s in v] for k, v in pool.items()}
    glyphs[digit] = [wrap(sample)]
    realhand.digit_samples = lambda: glyphs
    bad = 0
    others = [c for c in "0123456789" if c != digit]
    for n, t in enumerate(ZERO if digit == "0" else TEXTS):
        a, b = rng.choice(others, 2)
        got = layout_text([Paragraph(t.format(d=digit, a=a, b=b))], HandStyle(font="real", size=56, seed=n), width=2000).glyphs
        for chunk in proof.chunks(got):
            wrong, _ = proof._judge(got, chunk, 56, 0.07)
            bad += sum(got[i].ch == digit for i in wrong)
    return bad


def main() -> None:
    raw = load(sys.argv[1])
    pool = {d: [tidy_up(s) for s in raw[d] if shaped(d, s)] for d in sorted(raw)}
    where = {d: [n for n, s in enumerate(raw[d]) if shaped(d, s)] for d in sorted(raw)}
    out = {}
    for d, samples in pool.items():
        rng = np.random.default_rng(int(d))
        wide = np.array([np.ptp(np.concatenate(s)[:, 0]) for s in samples])
        score = [misses(d, s, pool, rng) for s in samples]
        fine = [i for i in np.argsort(np.abs(wide - np.median(wide)), kind="stable") if score[i] == 0 and where[d][i] not in SKIP.get(d, ())]
        print(d, "표본", len(raw[d]), "모양 통과", len(samples), "늘 맞게 읽힘", len(fine), "번호", [where[d][i] for i in fine[:KEEP]], flush=True)
        out[d] = [[np.round(q, 3).tolist() for q in samples[i]] for i in fine[:KEEP]]
    source = ("Pen-Based Recognition of Handwritten Digits, E. Alpaydin and F. Alimoglu (1996), UCI Machine Learning "
              "Repository, doi:10.24432/C5MG6K, CC BY 4.0. Writer 9; selected, smoothed and rescaled.")
    path = Path(realhand.DIGITS)
    path.write_text(json.dumps({"source": source, "glyphs": out}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(path, path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
