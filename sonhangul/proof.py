"""자동 검수: 쓴 글자를 기계로 다시 읽어 보고, 틀리게 읽힌 글자만 다른 표본으로 바꿔 쓴다.

판독기는 PP-OCRv5 korean(PaddleOCR, Apache-2.0)을 ONNX 로 바꾼 것이다. 처음 쓸 때 한 번 내려받는다(13MB).
판독기도 가끔 틀린다. 그래서 표본을 몇 번 바꿔도 안 읽히는 글자는 고치려 들지 않고 사람에게 알린다.
문장부호와 영문은 모양이 하나뿐이라 바꿀 것이 없으므로 한글과 숫자만 본다.
"""

from __future__ import annotations

import hashlib
import sys
import time
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .config import data_root
from .errors import SonError
from .jamo import decompose

_REPO = "https://huggingface.co/monkt/paddleocr-onnx/resolve/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/korean/"
_FILES = {
    "rec.onnx": "322f140154c820fcb83c3d24cfe42c9ec70dd1a1834163306a7338136e4f1eaa",
    "dict.txt": "a88071c68c01707489baa79ebe0405b7beb5cca229f4fc94cc3ef992328802d7",
}
ROUNDS = 8  # 한 글자를 몇 번까지 바꿔 써 볼지
_PLAIN_FONT = "gaegu"  # 판독기가 가장 잘 읽는 손글씨 폰트
# 펜 질감과 종이에 따라 획이 얇게도 굵게도 보인다. 두 굵기에서 모두 읽혀야 통과시킨다.
_VIEWS = (0.85, 1.25)
CHUNK = 14  # 한 번에 읽힐 글자 수. 줄이 길면 판독기가 자주 틀린다


def model_dir() -> Path:
    return data_root() / ".cache" / "proof"


def _fetch(name: str) -> Path:
    """내려받은 파일이 정해 둔 것과 똑같은지 확인하고 쓴다."""
    target = model_dir() / name
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    last: Exception | str = ""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(_REPO + name, timeout=120) as resp:
                data = resp.read()
            if hashlib.sha256(data).hexdigest() == _FILES[name]:
                tmp = target.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(target)
                return target
            last = "내용이 예상과 다름"
        except (urllib.error.URLError, OSError) as exc:
            last = exc
        if attempt < 2:
            time.sleep(5 * (attempt + 1))
    raise SonError(f"자동 검수용 판독기를 내려받지 못했습니다: {_REPO + name} ({last})")


_failed: str | None = None  # 한 번 실패하면 카드마다 다시 내려받으려 들지 않는다


def _reader():
    global _failed
    if _failed:
        raise SonError(_failed)
    try:
        return _load()
    except SonError as exc:
        _failed = str(exc)
        print(f"경고: 자동 검수 없이 씁니다. {_failed}", file=sys.stderr)
        raise


@lru_cache(maxsize=1)
def _load():
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SonError("자동 검수에는 onnxruntime 이 필요합니다: pip install onnxruntime") from exc
    if not (model_dir() / "rec.onnx").is_file():
        print("자동 검수용 판독기를 내려받는 중 (13MB, 처음 한 번만)", file=sys.stderr)
    model, words = _fetch("rec.onnx"), _fetch("dict.txt")
    chars = [""] + words.read_text(encoding="utf-8").rstrip("\n").split("\n") + [" "]
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    return session, session.get_inputs()[0].name, chars


def read(image: Image.Image) -> str:
    """흰 바탕에 검은 글씨 한 줄을 읽는다."""
    session, name, chars = _reader()
    w = max(96, round(image.width * 48 / image.height))
    a = np.asarray(image.convert("L").resize((w, 48), Image.Resampling.BILINEAR), np.float32) / 127.5 - 1
    best = session.run(None, {name: np.repeat(a[None, None], 3, axis=1)})[0][0].argmax(-1)
    keep = best[np.r_[True, best[1:] != best[:-1]]]
    return "".join(chars[k] for k in keep if 0 < k < len(chars))


def _checked(ch: str) -> bool:
    return decompose(ch) is not None or ch in "0123456789"


def misread(expected: str, got: str) -> list[int]:
    """expected 에서 잘못 읽힌 한글과 숫자의 자리. 빠지거나 끼어든 글자가 있어도 나머지는 맞춰 본다."""
    got = "".join(c for c in got if c.isalnum())
    n, m = len(expected), len(got)
    cost = np.zeros((n + 1, m + 1), int)
    cost[:, 0], cost[0] = range(n + 1), range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = min(cost[i - 1, j] + 1, cost[i, j - 1] + 1, cost[i - 1, j - 1] + (expected[i - 1] != got[j - 1]))
    wrong, i, j = [], n, m
    while i:
        if j and cost[i, j] == cost[i - 1, j - 1] + (expected[i - 1] != got[j - 1]):
            if expected[i - 1] != got[j - 1]:
                wrong.append(i - 1)
            i, j = i - 1, j - 1
        elif cost[i, j] == cost[i - 1, j] + 1:
            wrong.append(i - 1)
            i -= 1
        else:
            j -= 1
    return [k for k in reversed(wrong) if _checked(expected[k])]


def draw(glyphs, size: float, nib: float) -> Image.Image:
    """글자 몇 개만 가볍게 그린다. 펜 질감은 빼고 굵기만 지킨다."""
    from .render import _rasterize_glyph, _rasterize_strokes

    k = 56.0 / size
    parts = []
    for g in glyphs:
        if g.strokes is not None:
            parts.append(_rasterize_strokes([s * (k, k, 1.0) for s in g.strokes], nib * 56.0, 0.0, 2, 1))
        else:
            parts.append(_rasterize_glyph([c * k for c in g.contours], 2, 1))
    x0, y0 = min(b[0] for _, b in parts) - 9, min(b[1] for _, b in parts) - 5
    x1, y1 = max(b[2] for _, b in parts) + 9, max(b[3] for _, b in parts) + 5
    ink = np.zeros(((y1 - y0) * 2, (x1 - x0) * 2), np.float32)
    for mask, (bx, by, _, _) in parts:
        view = ink[(by - y0) * 2 :, (bx - x0) * 2 :][: mask.shape[0], : mask.shape[1]]
        np.maximum(view, mask, out=view)
    return Image.fromarray(np.uint8(255 - 255 * ink)).resize((x1 - x0, y1 - y0), Image.Resampling.BOX)


def describe_doubts(doubts: list[tuple[str, str]]) -> str:
    """예: '꼼'(꼼꼼히), '쥔'(쥔)"""
    return ", ".join(dict.fromkeys(f"'{ch}'({word})" for ch, word in doubts))


def chunks(glyphs) -> list[list[int]]:
    """줄마다, 긴 줄은 띄어쓰기에서 나눠 읽힐 묶음을 만든다."""
    out: list[list[int]] = []
    words: list[list[int]] = []
    for i, g in enumerate(glyphs):
        if i == 0 or g.space or g.line != glyphs[i - 1].line:
            words.append([])
        words[-1].append(i)
    for w in words:
        if out and glyphs[out[-1][-1]].line == glyphs[w[0]].line and len(out[-1]) + len(w) <= CHUNK:
            out[-1] = out[-1] + w
        else:
            out.append(w)
    return [c for c in out if any(_checked(glyphs[i].ch) for i in c)]


def _check(glyphs, chunk: list[int], size: float, nib: float) -> list[int]:
    """묶음에서 잘못 읽힌 글자의 자리(묶음 안에서 몇 번째인지)."""
    seen = [n for n, i in enumerate(chunk) if glyphs[i].ch.isalnum()]
    got = read(draw([glyphs[i] for i in chunk], size, nib))
    return [seen[k] for k in misread("".join(glyphs[chunk[n]].ch for n in seen), got)]


@lru_cache(maxsize=4096)
def _blind(text: str, view: float) -> frozenset[int]:
    """반듯한 폰트로 써도 판독기가 틀리는 자리. 이런 글자는 판독기 탓이므로 손대지 않는다("빕니다" → "법니다")."""
    from .render import HandStyle, Paragraph, layout_text

    try:
        style = HandStyle(font=_PLAIN_FONT, size=56.0, messiness=0.0, wobble=0.0, seed=0)
        glyphs = layout_text([Paragraph(text)], style, width=56 * 3 * len(text) + 200).glyphs
    except SonError:
        return frozenset()  # 폰트를 못 받으면 견주지 못한다. 틀린 것을 모두 알린다.
    if "".join(g.ch for g in glyphs) != text.replace(" ", ""):
        return frozenset()
    return frozenset(_check(glyphs, list(range(len(glyphs))), 56.0, view))


def _judge(glyphs, chunk: list[int], size: float, nib: float) -> tuple[list[int], list[int]]:
    """잘못 읽힌 글자를 (고쳐 쓸 것, 판독기 탓이라 확인할 수 없는 것)으로 나눈다."""
    text = "".join((" " if n and glyphs[i].space else "") + glyphs[i].ch for n, i in enumerate(chunk))
    wrong: set[int] = set()
    unsure: set[int] = set()
    for view in _VIEWS:
        found = _check(glyphs, chunk, size, nib * view)
        if found:
            blind = _blind(text, view)
            wrong.update(chunk[n] for n in found if n not in blind)
            unsure.update(chunk[n] for n in found if n in blind)
    return sorted(wrong), sorted(unsure - wrong)


def _word(glyphs, i: int) -> str:
    a = b = i
    while a > 0 and not glyphs[a].space and glyphs[a - 1].line == glyphs[a].line:
        a -= 1
    while b + 1 < len(glyphs) and not glyphs[b + 1].space and glyphs[b + 1].line == glyphs[b].line:
        b += 1
    return "".join(g.ch for g in glyphs[a : b + 1]).strip(".,!?~\"'")


def proofread(build, size: float, nib: float):
    """build(swaps) 로 배치한 글을 읽어 보고, 틀린 자리만 바꿔 가장 잘 읽히는 배치를 돌려준다.

    swaps 는 {글자 자리: 몇 번째 다른 표본}. 줄바꿈은 표본과 상관없이 정해지므로 자리는 바뀌지 않는다.
    """
    layout = build({})
    groups = chunks(layout.glyphs)
    wrong, unsure = {}, {}
    for k, c in enumerate(groups):
        wrong[k], unsure[k] = _judge(layout.glyphs, c, size, nib)
    first = sum(map(len, wrong.values()))
    best: dict[int, dict[int, int]] = {k: {} for k in wrong}
    tried: dict[int, int] = {}
    for _ in range(ROUNDS):
        todo = [k for k, w in wrong.items() if w]
        if not todo:
            break
        trial = {k: dict(best[k]) for k in best}
        for k in todo:
            for i in wrong[k]:
                tried[i] = trial[k][i] = tried.get(i, 0) + 1
        attempt = build({i: n for t in trial.values() for i, n in t.items()})
        for k in todo:
            now, blind = _judge(attempt.glyphs, groups[k], size, nib)
            if len(now) < len(wrong[k]):
                wrong[k], unsure[k], best[k] = now, blind, trial[k]
    swaps = {i: n for t in best.values() for i, n in t.items()}
    if swaps:
        layout = build(swaps)
    left = [i for w in wrong.values() for i in w]
    layout.doubts = [(layout.glyphs[i].ch, _word(layout.glyphs, i)) for i in sorted(left)]
    # 미덥지 않던 글자도 이 카드에서 제대로 읽혔으면 알릴 까닭이 없다.
    unread = {layout.glyphs[i].ch for w in (*wrong.values(), *unsure.values()) for i in w}
    layout.uncertain &= unread
    layout.fixed = first - len(left)
    layout.proofed = True
    return layout
