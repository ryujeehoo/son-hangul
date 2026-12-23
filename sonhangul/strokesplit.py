"""줄 단위로 쓴 획을 글자 단위로 나눈다. data/readable.json 을 다시 만들 때만 쓰는 개발용 모듈.

원본은 줄 단위라 어느 획이 어느 글자인지 적혀 있지 않다. 획은 쓴 순서대로 놓여 있으므로
차례로 끊어 글자에 나눠 주는 문제로 보고 동적 계획법으로 푼다.

1. 자모별 획수, 글자 폭, 글자 사이 틈으로 1차로 나눈다. 획수는 결과에서 다시 배운다.
2. 같은 글자끼리 평균 모양을 만들고, 경계를 한 획씩 옮겨 보며 모양이 가장 닮은 쪽을 고른다.

읽히는 표본을 고르는 일은 scripts/legibility 가 이어서 한다.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .errors import SonError
from .jamo import decompose, layout_of
from .penbank import clean_strokes

CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ",
        "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
_C0 = [1, 2, 1, 2, 4, 3, 3, 4, 8, 2, 4, 1, 3, 6, 4, 2, 3, 4, 3]
_J0 = [2, 3, 3, 4, 2, 3, 3, 4, 2, 4, 5, 3, 3, 2, 4, 5, 3, 3, 1, 2, 1]
_T0 = [0, 1, 2, 3, 1, 4, 4, 2, 3, 4, 6, 7, 5, 6, 7, 6, 3, 4, 6, 2, 4, 1, 3, 4, 2, 3, 4, 3]
GRID = 14


def _index(ch: str) -> tuple[int, int, int] | None:
    k = ord(ch) - 0xAC00
    return (k // 588, k % 588 // 28, k % 28) if 0 <= k < 11172 else None


# ── 1차 나누기 ──────────────────────────────────────────────


def _tokens(text: str) -> list[tuple[str, bool]]:
    toks, spaced = [], False
    for ch in text:
        if ch == " ":
            spaced = True
            continue
        toks.append((ch, spaced))
        spaced = False
    return toks


def expected_strokes(ch: str, counts) -> float:
    d = _index(ch)
    return float(counts[0][d[0]] + counts[1][d[1]] + counts[2][d[2]]) if d else 1.0


def align(text: str, strokes: list[np.ndarray], counts) -> tuple[float, list[tuple[str, int, int]]] | None:
    """획 목록을 글자에 차례로 나눠 준다. (글자당 평균 비용, [(글자, 시작 획, 끝 획)])"""
    toks = _tokens(text)
    n, m = len(strokes), len(toks)
    x0 = [float(s[:, 0].min()) for s in strokes]
    x1 = [float(s[:, 0].max()) for s in strokes]
    far = np.maximum.accumulate(x1)
    hangul = sum(1 for ch, _ in toks if _index(ch))
    if not hangul:
        return None
    unit = 0.86 * (max(x1) - min(x0)) / (hangul + 0.45 * text.count(" "))  # 글자 하나의 예상 폭
    inf = float("inf")
    best = [[inf] * (n + 1) for _ in range(m + 1)]
    back = [[0] * (n + 1) for _ in range(m + 1)]
    best[0][0] = 0.0
    for i, (ch, spaced) in enumerate(toks, 1):
        is_h = _index(ch) is not None
        want = expected_strokes(ch, counts)
        limit = int(want * 1.7 + 3) if is_h else 2
        sd = 0.55 * want**0.5 + 0.35
        prev, cur, bk = best[i - 1], best[i], back[i]
        for a in range(n + 1):
            base = prev[a]
            if base == inf:
                continue
            if not is_h and base + 3 < cur[a]:  # 문장부호를 안 쓰고 넘어간 경우
                cur[a], bk[a] = base + 3, a
            lo, hi = inf, -inf
            for b in range(a + 1, min(n, a + limit) + 1):
                lo, hi = min(lo, x0[b - 1]), max(hi, x1[b - 1])
                k, w = b - a, hi - lo
                if is_h:
                    cost = ((k - want) / sd) ** 2 + 0.8 * ((w - unit) / (0.28 * unit)) ** 2
                else:
                    cost = (w / (0.25 * unit)) ** 2 + 2 * (k - 1)
                if a:
                    gap = lo - far[a - 1]
                    if spaced:
                        cost += 0.6 * (max(0.0, 0.28 * unit - gap) / (0.12 * unit)) ** 2
                    else:
                        cost += (min(0.0, gap + 0.05 * unit) / (0.13 * unit)) ** 2
                        cost += 0.5 * (max(0.0, gap - 0.3 * unit) / (0.15 * unit)) ** 2
                if base + cost < cur[b]:
                    cur[b], bk[b] = base + cost, a
    if best[m][n] == inf:
        return None
    out, b = [], n
    for i in range(m, 0, -1):
        a = back[i][b]
        out.append((toks[i - 1][0], a, b))
        b = a
    return best[m][n] / m, out[::-1]


def _align_job(job):
    text, strokes, counts = job
    return align(text, strokes, counts)


def learn_counts(results, counts, quantile: float = 0.7):
    """나눈 결과에서 자모별 평균 획수를 다시 배운다(이어 쓰면 획수가 줄어든다)."""
    costs = [r[0] for r in results if r]
    good = float(np.quantile(costs, quantile))
    rows, ys = [], []
    for r in results:
        if r and r[0] <= good:
            for ch, a, b in r[1]:
                d = _index(ch)
                if d:
                    rows.append((d[0], 19 + d[1], 40 + d[2]))
                    ys.append(b - a)
    idx, y = np.array(rows), np.array(ys, float)
    prior = np.concatenate(counts)
    ata, aty, lam = np.zeros((68, 68)), np.zeros(68), 20.0
    for u in range(3):
        np.add.at(aty, idx[:, u], y)
        for v in range(3):
            np.add.at(ata, (idx[:, u], idx[:, v]), 1.0)
    sol = np.linalg.solve(ata + lam * np.eye(68), aty + lam * prior)
    c, j, t = np.maximum(sol[:19], 0.5), np.maximum(sol[19:40], 0.5), np.maximum(sol[40:], 0.0)
    t[0] = 0.0
    return [c, j, t]


# ── 모양으로 다듬기 ─────────────────────────────────────────


def densify(p: np.ndarray, step: float = 0.06) -> np.ndarray:
    """점 사이가 벌어진 획을 고른 간격으로 채운다."""
    d = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    s = np.r_[0.0, np.cumsum(d)]
    if s[-1] <= 0:
        return p[:1, :2]
    t = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1))
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


def descriptor(parts: list[np.ndarray]) -> np.ndarray:
    """글자를 GRID x GRID 칸에 담은 단위 벡터. 크기와 위치는 지우고 모양만 남긴다."""
    p = np.concatenate(parts)
    lo, hi = p.min(axis=0), p.max(axis=0)
    scale = max(float((hi - lo).max()), 1e-6)
    q = (p - (lo + hi) / 2) / scale * (GRID - 3) + (GRID - 1) / 2
    i = np.floor(q).astype(int)
    f = q - i
    v = np.zeros((GRID + 1) ** 2)
    for dx in (0, 1):
        for dy in (0, 1):
            w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
            v += np.bincount((i[:, 1] + dy) * (GRID + 1) + i[:, 0] + dx, w, minlength=v.size)
    g = np.sqrt(v.reshape(GRID + 1, GRID + 1))  # 천천히 쓴 곳이 지나치게 무거워지지 않게
    g[1:-1, 1:-1] = 0.4 * g[1:-1, 1:-1] + 0.15 * (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    v = g.ravel()
    return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


_TEMPLATES: dict[str, np.ndarray] = {}


def _set_templates(templates):
    _TEMPLATES.clear()
    _TEMPLATES.update(templates)


def _describe_job(job):
    strokes, segs = job
    dense = [densify(s) for s in strokes]
    return [descriptor(dense[a:b]) if b > a else None for _, a, b in segs]


def _refine_job(job):
    """경계마다 한 획씩 앞뒤로 옮겨 보고, 평균 모양에 가장 가까운 조합을 고른다."""
    strokes, segs = job
    dense = [densify(s) for s in strokes]
    n, m = len(strokes), len(segs)
    cuts = [segs[0][1]] + [b for _, _, b in segs]
    choice = [[cuts[0]]] + [
        [c for c in (cuts[i] - 1, cuts[i], cuts[i] + 1) if 0 <= c <= n] for i in range(1, m)
    ] + [[cuts[-1]]]
    memo: dict[tuple[int, int], np.ndarray] = {}

    def score(ch: str, a: int, b: int, moved: bool) -> float:
        if b < a or (b == a and _index(ch)):
            return 1e6
        t = _TEMPLATES.get(ch)
        if b == a or t is None:
            return 0.35 + 0.1 * moved
        if (a, b) not in memo:
            memo[(a, b)] = descriptor(dense[a:b])
        return 1.0 - float(memo[(a, b)] @ t) + 0.004 * moved

    best = [{cuts[0]: (0.0, None)}]
    for i in range(m):
        ch, a0, b0 = segs[i]
        layer: dict[int, tuple[float, int | None]] = {}
        for b in choice[i + 1]:
            for a, (base, _) in best[-1].items():
                c = base + score(ch, a, b, (a, b) != (a0, b0))
                if b not in layer or c < layer[b][0]:
                    layer[b] = (c, a)
        best.append(layer)
    b = cuts[-1]
    out = []
    for i in range(m, 0, -1):
        a = best[i][b][1]
        out.append((segs[i - 1][0], a, b))
        b = a
    return out[::-1]


def make_templates(all_segs, descs) -> dict[str, np.ndarray]:
    groups: dict[str, list[np.ndarray]] = {}
    for segs, ds in zip(all_segs, descs):
        for (ch, _, _), d in zip(segs, ds):
            if d is not None:
                groups.setdefault(ch, []).append(d)
    out = {}
    for ch, ds in groups.items():
        arr = np.stack(ds)
        t = np.median(arr, axis=0) if len(arr) > 4 else arr.mean(axis=0)
        for _ in range(2):  # 닮은 쪽 70% 로 다시 평균
            t = t / (np.linalg.norm(t) + 1e-9)
            sim = arr @ t
            t = arr[sim >= np.quantile(sim, 0.3)].mean(axis=0)
        out[ch] = (t / (np.linalg.norm(t) + 1e-9)).astype(np.float32)
    return out


# ── 은행 만들기 ─────────────────────────────────────────────


def build(parquet: Path, *, workers: int | None = None, log=lambda m: print(m, file=sys.stderr)) -> dict:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SonError("실제 손글씨를 쓰려면 pyarrow 가 필요합니다: pip install pyarrow\n"
            "폰트 글씨체로 쓰려면 --font nanum-pen 을 붙이세요.") from exc
    table = pq.read_table(parquet, columns=["text", "strokes"])
    lines = []
    for row in table.to_pylist():
        strokes = clean_strokes(row["strokes"])
        if len(strokes) >= 3:
            lines.append((row["text"], strokes))
    counts = [np.array(_C0) * 0.8, np.array(_J0) * 0.8, np.array(_T0) * 0.75]
    workers = workers or min(8, os.cpu_count() or 1)
    log(f"  {len(lines)}줄을 글자 단위로 나누는 중")
    with ProcessPoolExecutor(workers) as pool:
        sub = lines[::4]  # 획수는 일부만 보고 배워도 충분하다
        counts = learn_counts(list(pool.map(_align_job, [(t, s, counts) for t, s in sub], chunksize=40)), counts)
        res = list(pool.map(_align_job, [(t, s, counts) for t, s in lines], chunksize=40))
        counts = learn_counts(res, counts)
    keep = [i for i, r in enumerate(res) if r is not None]
    strokes = [lines[i][1] for i in keep]
    segs = [res[i][1] for i in keep]
    log("  같은 글자끼리 모양을 견줘 경계를 다듬는 중")
    for _ in range(2):
        with ProcessPoolExecutor(workers) as pool:
            descs = list(pool.map(_describe_job, zip(strokes, segs), chunksize=40))
        templates = make_templates(segs, descs)
        with ProcessPoolExecutor(workers, initializer=_set_templates, initargs=(templates,)) as pool:
            segs = list(pool.map(_refine_job, zip(strokes, segs), chunksize=40))
    with ProcessPoolExecutor(workers) as pool:
        descs = list(pool.map(_describe_job, zip(strokes, segs), chunksize=40))
    templates = make_templates(segs, descs)
    return {"strokes": strokes, "segs": segs, "descs": descs, "templates": templates, "counts": counts}


# 표본마다 저장하는 것: 줄 안에서 글자 높이의 중앙값을 1 로 둔 획들.
# x 는 글자 왼쪽 끝이 0, y 는 줄의 흐름(기울기를 뺀 가운데 선)이 0 이고 아래가 +.


def _normalize(strokes, seg):
    """한 줄에서 글자들의 (번호, 높이 중앙값, 줄 가운데 선) 을 구한다."""
    boxes = []
    for k, (ch, a, b) in enumerate(seg):
        if b > a and _index(ch):
            p = np.concatenate(strokes[a:b])
            boxes.append((k, *p[:, :2].min(axis=0), *p[:, :2].max(axis=0)))
    if len(boxes) < 5:
        return None
    arr = np.array(boxes)
    unit = float(np.median(arr[:, 4] - arr[:, 2]))
    fit = np.polyfit((arr[:, 1] + arr[:, 3]) / 2, (arr[:, 2] + arr[:, 4]) / 2, 1)
    return unit, fit


def _drop_period(parts: list[np.ndarray], unit: float) -> list[np.ndarray]:
    """문장 끝 글자에 묻어온 마침표(오른쪽 바깥의 점)를 떼어 낸다."""
    while len(parts) > 1 and np.ptp(parts[-1][:, :2], axis=0).max() < 0.12 * unit:
        body = np.concatenate(parts[:-1])
        lo, hi = body[:, :2].min(axis=0), body[:, :2].max(axis=0)
        x, y = parts[-1][:, :2].mean(axis=0)
        if x < lo[0] + 0.7 * (hi[0] - lo[0]) or y < lo[1] + 0.6 * (hi[1] - lo[1]):
            break
        parts = parts[:-1]
    return parts


def _side_branch(parts: list[np.ndarray]) -> bool | None:
    """가장 오른쪽 세로획의 오른쪽에 짧은 가지(ㅏ 의 곁줄기)가 있는지. 세로획을 못 찾으면 None."""
    dense = [densify(s, 0.03) for s in parts]
    p = np.concatenate(dense)
    height = max(float(np.ptp(p[:, 1])), 1e-6)
    stem = None
    for s in dense:
        d = np.diff(s, axis=0)
        steep = np.r_[np.abs(d[:, 1]) > 1.8 * np.abs(d[:, 0]), False]
        for run in np.split(np.arange(len(s)), np.flatnonzero(np.diff(steep.astype(int))) + 1):
            if steep[run[0]] and np.ptp(s[run, 1]) > 0.38 * height:
                x = s[run, 0].mean()
                if stem is None or x > stem[0]:
                    stem = (x, s[run])
    if stem is None:
        return None
    q = stem[1]
    fit = np.polyfit(q[:, 1], q[:, 0], 1)
    inside = (p[:, 1] > q[:, 1].min() + 0.08 * height) & (p[:, 1] < q[:, 1].max() - 0.05 * height)
    beyond = p[inside, 0] - np.polyval(fit, p[inside, 1])
    out = beyond > 0.03 * height  # 마침표 점은 세로획에서 떨어져 있고 길이가 없다
    return bool(out.sum() >= 3 and beyond[out].max() > 0.11 * height and np.ptp(beyond[out]) > 0.07 * height)


def _complete(ch: str, parts: list[np.ndarray]) -> bool:
    """줄을 자르다 획이 옆 글자로 넘어간 표본을 가려낸다.

    ㅏ 의 곁줄기는 짧고 오른쪽 끝에 있어 다음 글자로 넘어가기 쉽다. 그러면 '하' 가 '히' 로 읽힌다.
    거꾸로 앞 글자의 곁줄기가 이 글자 왼쪽에 붙어 온 것도 버린다.
    """
    jung = decompose(ch)[1]
    if len(parts) > 1:
        rest = np.concatenate(parts[1:])
        if parts[0][:, 0].max() < rest[:, 0].min() + 0.04 and np.ptp(parts[0][:, 1]) < 0.3 * np.ptp(rest[:, 1]):
            return False
    branch = _side_branch(parts)
    if jung in "ㅏㅑㅘ":
        return branch is True
    if jung in "ㅣㅓㅔㅕㅖㅐㅒㅙㅚㅝㅞㅟㅢ" and not decompose(ch)[2]:
        return branch is not True
    return True


def split_jamo(ch: str, strokes: list[np.ndarray], counts) -> tuple[int, int] | None:
    """획을 쓴 순서대로 초성 [:i], 중성 [i:j], 종성 [j:] 으로 나눈다. 이어 써서 못 나누면 None."""
    d = _index(ch)
    parts = decompose(ch)
    n = len(strokes)
    lay = layout_of(parts[1])
    want = [counts[0][d[0]], counts[1][d[1]], counts[2][d[2]]]
    lo = np.array([s[:, :2].min(axis=0) for s in strokes])
    hi = np.array([s[:, :2].max(axis=0) for s in strokes])

    def overlap(a, b, c, e, axis):  # 앞 덩어리의 끝이 뒤 덩어리의 시작을 넘은 정도
        return max(0.0, float(hi[a:b, axis].max() - lo[c:e, axis].min()))

    whole = np.maximum(hi.max(axis=0) - lo.min(axis=0), 1e-6)

    def has_vowel_stroke(i: int, j: int) -> bool:
        """중성으로 묶은 획에 모음의 긴 줄기(ㅏ 의 세로획, ㅗ 의 가로획)가 들어 있는지."""
        size = (hi[i:j].max(axis=0) - lo[i:j].min(axis=0)) / whole
        return bool(size[1] > (0.36 if parts[2] else 0.6) if lay == "v" else size[0] > 0.5 if lay == "h" else True)

    best, found = 1e9, None
    for i in range(1, n):
        for j in range(i + 1, n) if parts[2] else (n,):
            if not has_vowel_stroke(i, j):
                continue
            cost = ((i - want[0]) / 0.7) ** 2 + ((j - i - want[1]) / 0.7) ** 2
            if parts[2]:
                cost += ((n - j - want[2]) / 0.7) ** 2 + (overlap(0, j, j, n, 1) / 0.15) ** 2
            ox, oy = overlap(0, i, i, j, 0), overlap(0, i, i, j, 1)
            cost += ({"v": ox, "h": oy, "m": min(ox, oy)}[lay] / 0.12) ** 2
            if cost < best:
                best, found = cost, (i, j)
    return found if best < 9 else None
