"""실제 사람이 쓴 획으로 글을 쓴다.

폰트를 비트는 대신, 글자마다 실제로 여러 번 쓴 표본(penbank) 가운데 하나를 골라 놓는다.
같은 글자가 달라 보이는 것은 사람이 정말 다르게 썼기 때문이다. 글자 사이는 폭이 아니라
획과 획 사이의 거리로 맞춘다. 그래서 사람처럼 앞 글자의 빈 곳으로 다음 글자가 들어간다.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .fonts import MY_PREFIX, REAL_FONT, FontChain
from .jamo import decompose, layout_of
from .penbank import load_bank

EM = 0.86  # 글자 높이의 중앙값(em). 폰트 글씨와 크기를 맞춘다.
# 이웃한 글자의 획 중심선 사이 거리(글자 높이의 배수). 실제로 잰 중앙값은 0.055, 위쪽 1/4 은 0.136 이다.
# 중앙값을 그대로 쓰면 펜 굵기(약 0.07) 때문에 획이 붙어 뭉쳐 보여서 넓은 쪽에 맞췄다.
GAP = 0.13
SPACE = 0.40  # 어절 사이 거리
MY_GAP = 0.23  # 내 글씨는 한 칸에 한 글자씩 쓴 것이라 원래 간격을 모른다. 붙어 보이지 않게 넉넉히 둔다.

DIGITS = Path(__file__).parent / "data" / "digits.json"  # 한 사람이 펜으로 쓴 숫자 표본

# 한글 자료에 없는 기호. 숫자는 digits.json 이 없을 때만 쓴다. (x, y) 는 글자 높이의 배수, y 는 가운데가 0 이고 아래가 +.
_MARKS: dict[str, list[list[tuple[float, float]]]] = {
    "0": [[(.24, -.32), (.08, -.2), (.03, .05), (.1, .28), (.24, .32), (.38, .16), (.4, -.1), (.33, -.28), (.2, -.33)]],
    "1": [[(.1, -.34), (.09, 0), (.06, .33)]],
    "2": [[(.05, -.2), (.13, -.32), (.28, -.32), (.34, -.18), (.24, .06), (.03, .31), (.2, .28), (.4, .3)]],
    "3": [[(.06, -.28), (.2, -.34), (.32, -.24), (.27, -.08), (.15, -.02), (.3, .05), (.34, .2), (.2, .33), (.03, .27)]],
    "4": [[(.24, -.34), (.12, -.08), (.03, .1), (.2, .1), (.42, .07)], [(.3, -.12), (.28, .1), (.26, .34)]],
    "5": [[(.1, -.31), (.08, -.16), (.06, -.02), (.2, -.07), (.33, .04), (.32, .22), (.18, .33), (.02, .28)],
          [(.1, -.31), (.24, -.32), (.38, -.34)]],
    "6": [[(.28, -.34), (.13, -.16), (.05, .08), (.09, .28), (.23, .32), (.33, .2), (.28, .06), (.16, .04), (.07, .14)]],
    "7": [[(.05, -.12), (.06, -.3), (.2, -.31), (.37, -.32), (.3, -.08), (.21, .14), (.16, .34)]],
    "8": [[(.32, -.24), (.2, -.34), (.09, -.24), (.17, -.06), (.31, .1), (.3, .27), (.16, .33), (.05, .22), (.13, .05),
           (.28, -.1), (.33, -.25)]],
    "9": [[(.32, -.2), (.2, -.33), (.06, -.22), (.08, -.06), (.2, -.03), (.32, -.16), (.31, .08), (.25, .34)]],
    "-": [[(.03, .02), (.16, .0), (.3, .01)]],
    "~": [[(.03, .06), (.1, -.03), (.2, .02), (.3, .07), (.4, -.03)]],
    "(": [[(.17, -.42), (.06, -.18), (.05, .15), (.16, .42)]],
    ")": [[(.04, -.42), (.15, -.18), (.16, .15), (.04, .42)]],
    "/": [[(.27, -.38), (.15, .02), (.02, .4)]],
    ":": [[(.05, -.12), (.055, -.11)], [(.05, .2), (.055, .21)]],
    "'": [[(.05, -.42), (.03, -.27)]],
    '"': [[(.05, -.42), (.03, -.27)], [(.16, -.43), (.14, -.28)]],
    "%": [[(.12, -.3), (.04, -.2), (.1, -.1), (.18, -.2), (.12, -.3)], [(.42, -.34), (.22, .02), (.05, .34)],
          [(.38, .08), (.3, .18), (.36, .3), (.45, .2), (.38, .08)]],
    "+": [[(.03, .02), (.3, .0)], [(.17, -.14), (.16, .16)]],
    ".": [[(.03, .38), (.05, .40), (.045, .43), (.03, .41), (.03, .38)]],
    "♡": [[(.25, -.06), (.17, -.22), (.04, -.16), (.06, .04), (.26, .3), (.46, .02), (.46, -.18), (.33, -.22), (.25, -.05)]],
}
_ALIAS = {"·": ".", "’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "…": "...", "。": ".", "，": ",", "♥": "♡"}
_LOW = {".", ","}


def smooth(s: np.ndarray, step: float) -> np.ndarray:
    """띄엄띄엄 찍힌 점을 부드러운 곡선(Catmull-Rom)으로 잇고 step 간격으로 채운다."""
    if len(s) < 2:
        return s
    p = np.vstack([2 * s[0] - s[1], s, 2 * s[-1] - s[-2]])
    out = [s[:1]]
    for a, b, c, d in zip(p[:-3], p[1:-2], p[2:-1], p[3:]):
        n = max(1, int(math.ceil(math.hypot(*(c - b)[:2]) / step)))
        t = (np.arange(1, n + 1) / n)[:, None]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    return np.vstack(out)


def soften(s: np.ndarray, amount: float) -> np.ndarray:
    """획의 모서리를 둥글린다. 양 끝은 그대로 두어 획 길이와 만나는 자리가 달라지지 않는다."""
    if len(s) < 4 or amount <= 0:
        return s
    step = np.hypot(np.diff(s[:, 0]), np.diff(s[:, 1]))
    t = np.r_[0.0, np.cumsum(step)]
    if t[-1] < 0.12:
        return s
    n = max(5, int(t[-1] / 0.035))
    u = np.linspace(0, t[-1], n)
    q = np.stack([np.interp(u, t, s[:, k]) for k in range(3)], axis=1)
    for _ in range(max(1, round(3 * amount))):
        q[1:-1] = 0.5 * q[1:-1] + 0.25 * (q[:-2] + q[2:])
    return q


def lean(strokes: list[np.ndarray]) -> tuple[float, float]:
    """글자에서 (가로획이 기운 정도, 세로획이 기운 정도)를 잰다. 가로획은 dy/dx, 세로획은 dx/dy. 반듯하면 0."""
    d = np.concatenate([np.diff(s[:, :2], axis=0) for s in strokes if len(s) > 1])
    flat = np.abs(d[:, 0]) > 2.5 * np.abs(d[:, 1])
    steep = np.abs(d[:, 1]) > 2.5 * np.abs(d[:, 0])

    def mean(num, den, pick):  # 긴 획일수록 무겁게 본다
        length = np.abs(den[pick])
        return float(np.sum(num[pick] * np.sign(den[pick])) / length.sum()) if length.sum() > 0.25 else 0.0

    return mean(d[:, 1], d[:, 0], flat), mean(d[:, 0], d[:, 1], steep)


def straighten(strokes: list[np.ndarray], amount: float) -> list[np.ndarray]:
    """기운 가로획과 세로획을 amount 만큼 바로 세운다. 획의 모양과 떨림은 그대로 남는다."""
    a, b = lean(strokes)
    a, b = np.clip(a, -0.3, 0.3) * amount, np.clip(b, -0.3, 0.3) * amount
    lo, hi = _bbox(strokes)
    cx, cy = (lo + hi) / 2
    out = []
    for s in strokes:
        q = np.array(s, dtype=float)
        x, y = q[:, 0] - cx, q[:, 1] - cy
        q[:, 0], q[:, 1] = x - b * y + cx, y - a * x + cy
        out.append(q)
    return out


def _bbox(strokes):
    p = np.concatenate(strokes)
    return p[:, :2].min(axis=0), p[:, :2].max(axis=0)


def _part(sample: dict, role: int) -> list[np.ndarray]:
    i, j = sample["split"]
    s = sample["strokes"]
    return [s[:i], s[i:j], s[j:]][role]


def compose_glyph(ch: str, glyphs: dict) -> dict | None:
    """표본에 없는 글자를, 짜임이 같은 다른 글자의 실제 자모를 모아 만든다."""
    parts = decompose(ch)
    if parts is None:
        return None
    lay, has = layout_of(parts[1]), bool(parts[2])
    base, donors = None, [None, None, None]
    best = -1
    for other, samples in glyphs.items():
        q = decompose(other)
        if q is None or layout_of(q[1]) != lay or bool(q[2]) != has:
            continue
        sample = next((s for s in samples if s["split"]), None)
        if sample is None:
            continue
        same = [a == b for a, b in zip(parts, q)]
        rank = 2 * same[1] + same[0] + same[2]  # 모음이 같은 글자를 바탕으로 삼는 편이 자리가 맞는다
        if rank > best:
            best, base = rank, (sample, same)
        for r in range(3):
            if same[r] and donors[r] is None:
                donors[r] = sample
    if base is None:
        return None
    sample, same = base
    out: list[np.ndarray] = []
    split = []
    for r in range(3 if has else 2):
        old = _part(sample, r)
        if not same[r]:
            if donors[r] is None:
                return None
            new = _part(donors[r], r)
            (lo, hi), (nlo, nhi) = _bbox(old), _bbox(new)
            k = np.clip((hi - lo) / np.maximum(nhi - nlo, 0.08), 0.75, 1.3)
            old = [np.c_[(s[:, :2] - (nlo + nhi) / 2) * k + (lo + hi) / 2, s[:, 2]] for s in new]
        out += old
        split.append(len(out))
    return {"strokes": out, "split": (split[0], split[1])}


@lru_cache(maxsize=1)
def digit_samples() -> dict[str, list[dict]]:
    """숫자마다 실제로 쓴 표본들. 좌표는 _MARKS 와 같은 단위다."""
    if not DIGITS.is_file():
        return {}
    listed = json.loads(DIGITS.read_text(encoding="utf-8"))["glyphs"]
    return {
        ch: [{"strokes": [np.c_[np.array(s, float), np.ones(len(s))] for s in strokes], "split": None} for strokes in samples]
        for ch, samples in listed.items()
    }


class RealHand:
    def __init__(self, rng: np.random.Generator, messiness: float, flow: float = 0.0, tidy: float = 0.0,
                 font: str = REAL_FONT):
        self.flow = flow
        self.tidy = tidy
        self.sorted: dict[str, list[dict]] = {}
        self.font = font
        if font.startswith(MY_PREFIX):
            from .myhand import load_hand

            bank = load_hand(font[len(MY_PREFIX):])
            self.glyphs = bank["glyphs"]
        else:
            bank = load_bank()
            self.glyphs = {**bank["glyphs"], **digit_samples()}
        self.weak = bank.get("weak", set())
        self.uncertain: set[str] = set()
        self.rng = rng
        self.messiness = messiness
        self.recent: dict[str, list[int]] = {}
        self.made: dict[str, dict | None] = {}
        self.missing: set[str] = set()
        self._font: FontChain | None = None

    def pick(self, ch: str, swap: int = 0) -> dict | None:
        """표본 하나를 고른다. 흐트러짐이 작으면 평균 모양에 가까운 것 몇 개, 크면 모두에서 고른다.

        swap 이 있으면 원래 고른 것 대신 그만큼 뒤의 다른 표본을 준다. 난수와 기록은 그대로 두어 다른 글자가 바뀌지 않는다.
        """
        mine = self.font != REAL_FONT  # 내 글씨는 문장부호도 직접 쓴 것이 있으면 그것을 쓴다
        samples = self.glyphs.get(ch) if mine or ch not in _MARKS or ch.isdigit() else None
        if ch in self.weak or (not samples and decompose(ch)):
            self.uncertain.add(ch)  # 판독기로 확인하지 못한 글자
        if not samples:
            if ch not in self.made:
                self.made[ch] = (None if mine else compose_glyph(ch, self.glyphs)) or self._mark(ch)
            return self.made[ch]
        everything = samples
        if self.tidy > 0:
            samples = self._straight(ch, samples)
        elif self.flow > 0:
            samples = self._joined(ch, samples)
        if self.messiness <= 0:
            return self._other(samples, everything, 0, [], swap)
        # 단정한 글씨도 줄과 크기만 고를 뿐 글자 모양은 쓸 때마다 다르다. 표본을 너무 줄이면 도장처럼 보인다.
        pool = min(len(samples), max(6, int(round(8 * self.messiness))))
        used = self.recent.setdefault(ch, [])
        free = [i for i in range(pool) if i not in used] or list(range(pool))
        i = int(self.rng.choice(free))
        chosen = self._other(samples, everything, i, used, swap)
        used.append(i)
        del used[: max(0, len(used) - pool // 2)]  # 바로 앞에 쓴 모양이 또 나오지 않게
        return chosen

    @staticmethod
    def _other(samples: list[dict], everything: list[dict], i: int, used: list[int], swap: int) -> dict:
        """스타일에 맞는 표본부터, 바로 앞에 쓴 것은 뒤로 미루고, 모자라면 나머지 표본에서 고른다."""
        if swap <= 0:
            return samples[i]
        order = [(i + k) % len(samples) for k in range(1, len(samples))]
        pool = [samples[j] for j in order if j not in used] + [samples[j] for j in order if j in used]
        mine = {id(s) for s in samples}
        pool += [s for s in everything if id(s) not in mine]
        return pool[(swap - 1) % len(pool)] if pool else samples[i]

    def _joined(self, ch: str, samples: list[dict]) -> list[dict]:
        """획을 이어 쓴(획수가 적은) 표본만 남긴다. 모두 읽히는 것으로 확인된 표본이라 흘려도 알아볼 수 있다."""
        if ch not in self.sorted:
            order = sorted(samples, key=lambda s: len(s["strokes"]))
            limit = len(order[min(3, len(order) - 1)]["strokes"])
            self.sorted[ch] = [s for s in order if len(s["strokes"]) <= limit][: max(4, round(len(order) * (1 - 0.5 * self.flow)))]
        return self.sorted[ch]

    def _straight(self, ch: str, samples: list[dict]) -> list[dict]:
        """가장 반듯한 표본 몇 개만 남긴다: 획이 덜 기울고, 높이와 폭이 보통에 가깝고, 이어 쓰지 않은 것."""
        if ch not in self.sorted:
            size = np.array([np.ptp(np.concatenate(s["strokes"])[:, :2], axis=0) for s in samples])
            count = np.array([len(s["strokes"]) for s in samples])
            tilt = np.array([sum(np.abs(lean(s["strokes"]))) for s in samples])
            odd = np.abs(size / np.median(size, axis=0) - 1).sum(axis=1)
            order = np.argsort(2.0 * tilt + odd + 0.12 * np.maximum(0, np.median(count) - count), kind="stable")
            self.sorted[ch] = [samples[i] for i in order[: max(4, len(order) // 3)]]
        return self.sorted[ch]

    def _mark(self, ch: str) -> dict | None:
        if ch in _MARKS:
            return {"strokes": [np.array([(x, y, 1.0) for x, y in s]) for s in _MARKS[ch]], "split": None}
        # 영문 등은 폰트 윤곽선으로 대신한다.
        if self._font is None:
            self._font = FontChain("nanum-pen")
        g = self._font.lookup(ch)
        if g is None or not g.contours:
            self.missing.add(ch)
            return None
        mid = 0.32
        return {"contours": [np.c_[c[:, 0], mid - c[:, 1]] / EM for c in g.contours], "split": None}


def _apply_habits(ch: str, sample: dict, habits, wobble) -> list[np.ndarray]:
    """버릇을 자모별로 입힌다. 못 나눈 글자는 그대로 둔다."""
    from .habits import _role_scales

    strokes = sample["strokes"]
    parts = decompose(ch)
    if parts is None or habits.plain or not sample["split"]:
        return strokes
    scales = _role_scales(habits, *parts, wobble)
    out = []
    for r, role in enumerate(("cho", "jung", "jong") if parts[2] else ("cho", "jung")):
        sx, sy, dy = scales[role]
        part = _part(sample, r)
        if not part:
            continue
        lo, hi = _bbox(part)
        c = (lo + hi) / 2
        out += [np.c_[(s[:, :2] - c) * (sx, sy) + c - (0.0, dy / EM), s[:, 2]] for s in part]
    return out


BANDS = 14


def _profile(points: np.ndarray, right: bool) -> np.ndarray:
    """높이를 띠로 나눠 띠마다 가장 오른쪽(왼쪽) 끝을 적는다. 위아래 띠로 조금 번지게 한다."""
    band = np.clip(((points[:, 1] + 0.9) / 1.8 * BANDS).astype(int), 0, BANDS - 1)
    out = np.full(BANDS, -np.inf if right else np.inf)
    (np.maximum if right else np.minimum).at(out, band, points[:, 0])
    pad = np.pad(out, 1, constant_values=out.dtype.type(-np.inf if right else np.inf))
    near = np.stack([pad[:-2], pad[2:]])
    return np.maximum(out, near.max(axis=0) - 0.04) if right else np.minimum(out, near.min(axis=0) + 0.04)


def _advance(prev: np.ndarray, cur: np.ndarray, prev_w: float, gap: float) -> float:
    """앞 글자를 기준으로 다음 글자를 놓을 x. 획끼리 gap 만큼 떨어지되 너무 파고들지는 않게."""
    need = _profile(prev, True) - _profile(cur, False)
    need = need[np.isfinite(need)]
    x = float(need.max()) + gap if len(need) else 0.0
    return max(x, prev_w - 0.07)  # 더 파고들면 "겨줘" 처럼 획이 엉킨다


def layout_real(paragraphs, style, *, width, height, margin, baselines, first_line, rng):
    from .render import Layout, PlacedGlyph, _wrap

    size, m, wob, habits = style.size, style.messiness, style.wobble, style.habits
    near = GAP if style.font == REAL_FONT else MY_GAP
    space = SPACE + near - GAP
    unit = size * EM  # 글자 높이 1 에 해당하는 px
    top, right, bottom, left = margin
    max_w = width - left - right
    line_h = style.line_height * size
    hand = RealHand(rng, m, style.flow, style.tidy, style.font)
    track = (style.tracking + habits.spacing) / EM
    slant = habits.slant if habits.slant is not None else (style.slant if style.slant is not None else 0.0)
    calm = {"cho": 1.0, "jung": 1.0, "jong": 1.0}

    widths: dict[str, float] = {" ": space}

    def expand(text: str) -> str:
        return "".join(_ALIAS.get(c, c) for c in text)

    def width_of(s: str) -> float:  # 줄바꿈 계산용 어림 폭
        total = 0.0
        for ch in s:
            if ch not in widths:
                samples = hand.glyphs.get(ch) or [(style.font == REAL_FONT and compose_glyph(ch, hand.glyphs)) or hand._mark(ch)]
                w = [float(np.concatenate(g.get("strokes") or g["contours"])[:, 0].max()) for g in samples if g]
                widths[ch] = (float(np.median(w)) + 0.03 + near - GAP + 0.05 * style.tidy) * habits.width + track if w else 0.4
            total += widths[ch]
        return total * unit

    rows = []
    for para in paragraphs:
        for i, line in enumerate(_wrap(expand(para.text), max_w * 0.97, width_of)):
            rows.append((line, para.align, para.space_before if i == 0 else 0.0))

    placed: list[PlacedGlyph] = []
    used: list[float] = []
    y = top + size * 0.95
    line_index, overflow = first_line, False
    for row, (text, align, before) in enumerate(rows):
        if baselines is not None:
            line_index += int(round(before))
            if line_index >= len(baselines):
                overflow = True
                break
            base = baselines[line_index] - 0.62 * unit  # 글자 밑이 줄 바로 위에 오게
            line_index += 1
        else:
            y += before * line_h
            base = y - 0.35 * unit
            y += line_h
        base += rng.normal(0, 0.015) * unit * wob
        slope = math.tan(math.radians(rng.normal(0, 0.28) * wob))
        items = []  # (글자, 표본 좌표 획 또는 윤곽선, 획인지, x)
        x, prev, prev_w, gap = 0.0, None, 0.0, 0.0
        before_mark = False
        for ch in text:
            if ch == " ":
                gap += space * rng.uniform(0.88, 1.15)
                continue
            sample = hand.pick(ch, style.swaps.get(len(placed) + len(items), 0))
            if sample is None:
                gap += 0.3
                continue
            is_stroke = "strokes" in sample
            shapes = _apply_habits(ch, sample, habits, calm) if is_stroke else sample["contours"]
            if is_stroke and style.tidy > 0 and decompose(ch):
                shapes = straighten(shapes, 0.75 * style.tidy)
            hangul = decompose(ch) is not None
            pts = np.concatenate(shapes)
            # 표본이 줄에서 오르내린 정도는 그대로 두되, 기본값에서는 절반쯤으로 눌러 줄을 맞춘다.
            mid = float(pts[:, 1].min() + pts[:, 1].max()) / 2 if hangul else 0.0
            settle = mid * (1 - min(1.0, 0.45 * wob)) if hangul else 0.0
            k = 1.0
            if hangul:  # 유난히 크거나 작은 표본은 흐트러짐이 작을수록 보통 크기로 당긴다
                h = float(np.ptp(pts[:, 1]))
                ref = _typical_height(ch, hand)
                ref *= (1.0 / ref) ** (0.35 * style.tidy)  # 글자마다 다른 높이도 조금 고르게
                k = (ref / max(h, 1e-6)) ** (1 - min(1.0, 0.5 * m))
            elif is_stroke and ch in _MARKS and m > 0:
                k = 1 + rng.normal(0, 0.03) * m
            out = []
            for s in shapes:
                q = soften(np.array(s, dtype=float), style.flow) if is_stroke else np.array(s, dtype=float)
                q[:, 1] = (q[:, 1] - settle) * k
                q[:, 0] = q[:, 0] * k * habits.width - slant * q[:, 1]
                out.append(q)
            pts = np.concatenate(out)
            shift = pts[:, 0].min()
            for q in out:
                q[:, 0] -= shift
            dense = np.concatenate([smooth(q, 0.05) for q in out]) if is_stroke else np.concatenate(out)
            w = float(dense[:, 0].max())
            if prev is not None:
                if gap > 0:
                    x += prev_w + gap + track
                elif ch in _LOW or ch in ",.!?":
                    # 내 글씨의 느낌표가 앞 글자에 붙으면 모음 획처럼 읽힌다("안녕!" → "안녱")
                    x += prev_w + (0.18 if ch in "!?" and style.font != REAL_FONT else 0.07)
                else:
                    loose = 0.05 if ch in _MARKS or before_mark else 0.0  # 숫자는 붙여 쓰면 읽기 어렵다
                    x += _advance(prev, dense, prev_w, near + loose + 0.05 * style.tidy + rng.normal(0, 0.02) * m) + track
            items.append((ch, out, is_stroke, x, gap > 0))
            prev, prev_w, gap = dense, w, 0.0
            before_mark = ch in _MARKS
        total = (x + prev_w) * unit
        if align == "right":
            offset = left + max_w - total - abs(rng.normal(0, 0.04 * size)) * wob
        elif align == "center":
            offset = left + (max_w - total) / 2
        else:
            offset = left + abs(rng.normal(0, 0.05 * size)) * wob
        for ch, shapes, is_stroke, gx, spaced in items:
            px = []
            for q in shapes:
                x_px = offset + (gx + q[:, 0]) * unit
                y_px = base + q[:, 1] * unit + slope * (x_px - offset)
                px.append(np.c_[x_px, y_px, q[:, 2]] if is_stroke else np.c_[x_px, y_px])
            if is_stroke:
                px = [smooth(s, max(0.5, 0.012 * size)) for s in px]
                placed.append(PlacedGlyph(ch, [s[:, :2] for s in px], px, row, spaced))
            else:
                placed.append(PlacedGlyph(ch, px, None, row, spaced))
        used.append(base + 0.35 * unit if baselines is None else baselines[line_index - 1])

    end = y if baselines is None else (used[-1] if used else top) + line_h
    content = max(end + bottom - line_h * 0.45, top + bottom + size)
    if height is None:
        height = int(math.ceil(content))
    return Layout(placed, width, height, used, set(hand.missing), overflow, line_index, content, set(hand.uncertain))


_HEIGHTS: dict[tuple[str, str], float] = {}


def _typical_height(ch: str, hand: RealHand) -> float:
    key = hand.font, ch
    if key not in _HEIGHTS:
        samples = hand.glyphs.get(ch) or [hand.made.get(ch) or {"strokes": [np.array([[0, -0.5, 1], [0, 0.5, 1]])]}]
        _HEIGHTS[key] = float(np.median([np.ptp(np.concatenate(s.get("strokes") or s["contours"])[:, 1]) for s in samples]))
    return _HEIGHTS[key]
