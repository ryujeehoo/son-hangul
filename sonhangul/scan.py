"""사진 속 글씨를 펜 획으로 바꾼다: 귀퉁이 표시 찾기 → 종이 펴기 → 잉크 가르기 → 획 따라가기.

쓰기 종이(myhand.py)의 네 귀퉁이에는 가운데가 찬 네모 고리가 있다. 비스듬히 찍은 사진도 이 넷으로 반듯하게 편다.
모든 계산은 이 컴퓨터 안에서 하고 사진을 밖으로 보내지 않는다.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .errors import SonError

DETECT = 1700  # 귀퉁이를 찾을 때 줄여서 보는 긴 변(px)
MIN_SIDE = 1100  # 이보다 작은 사진은 획이 뭉개진다


def label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """붙어 있는 픽셀(8방향)에 같은 번호를 매긴다. 가로 토막끼리 이어 붙여 큰 사진도 빠르다."""
    h, w = mask.shape
    edge = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(edge == 1)
    _, ends = np.nonzero(edge == -1)
    parent = list(range(len(rows)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = np.searchsorted(rows, np.arange(h + 1)).tolist()
    s, e = starts.tolist(), ends.tolist()
    for y in range(1, h):
        i, j, i_end, j_end = first[y - 1], first[y], first[y], first[y + 1]
        while i < i_end and j < j_end:
            if s[i] <= e[j] and s[j] <= e[i]:
                a, b = root(i), root(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            if e[i] < e[j]:
                i += 1
            else:
                j += 1
    roots = np.array([root(i) for i in range(len(rows))], dtype=int)
    names, number = np.unique(roots, return_inverse=True) if len(roots) else (np.array([]), np.array([], int))
    delta = np.zeros((h, w + 1), dtype=np.int64)
    np.add.at(delta, (rows, starts), number + 1)
    np.add.at(delta, (rows, ends), -(number + 1))
    return np.cumsum(delta, axis=1)[:, :w].astype(np.int32), len(names)


def _boxes(labels: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """덩어리마다 (x0, y0, x1, y1) 과 넓이."""
    ys, xs = np.nonzero(labels)
    n = labels[ys, xs] - 1
    box = np.tile([1e9, 1e9, -1.0, -1.0], (count, 1))
    np.minimum.at(box[:, 0], n, xs)
    np.minimum.at(box[:, 1], n, ys)
    np.maximum.at(box[:, 2], n, xs)
    np.maximum.at(box[:, 3], n, ys)
    return box, np.bincount(n, minlength=count)


def flatten_light(gray: Image.Image, window: float) -> np.ndarray:
    """그늘과 조명 차이를 지운다. 종이는 1 근처, 잉크는 그보다 작은 값이 된다."""
    k = max(1, int(window / 8))
    small = gray.resize((max(8, gray.width // k), max(8, gray.height // k)), Image.Resampling.BOX)
    paper = small.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(4))
    back = np.asarray(paper.resize(gray.size, Image.Resampling.BILINEAR), np.float32)
    return np.asarray(gray, np.float32) / np.maximum(back, 8.0)


def open_photo(path: str | Path) -> Image.Image:
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
            gray = im.convert("L")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        hint = "\n아이폰 사진(HEIC)이면 JPG 로 바꿔 주세요." if Path(path).suffix.lower() in (".heic", ".heif") else ""
        raise SonError(f"사진을 열지 못했습니다: {path}\n({exc}){hint}") from exc
    if max(gray.size) < MIN_SIDE:
        raise SonError(f"사진이 너무 작습니다({gray.width}x{gray.height}): {path}\n긴 쪽이 {MIN_SIDE}px 넘게, 되도록 원본 그대로 올려 주세요.")
    return gray


def find_markers(gray: Image.Image) -> list[np.ndarray]:
    """귀퉁이 표시의 중심으로 보이는 네 점의 묶음들. 그럴듯한 것부터."""
    k = min(1.0, DETECT / max(gray.size))
    small = gray.resize((round(gray.width * k), round(gray.height * k)), Image.Resampling.BOX) if k < 1 else gray
    flat = flatten_light(small.filter(ImageFilter.GaussianBlur(0.8)), max(small.size) * 0.09)
    labels, count = label(flat < 0.62)
    if not count:
        return []
    box, area = _boxes(labels, count)
    w, h = box[:, 2] - box[:, 0] + 1, box[:, 3] - box[:, 1] + 1
    size, center = np.sqrt(w * h), np.stack([box[:, 0] + box[:, 2], box[:, 1] + box[:, 3]], 1) / 2
    squarish = (w / h > 0.55) & (w / h < 1.8)
    long = max(small.size)
    outer = np.nonzero(squarish & (size > long * 0.012) & (size < long * 0.09) & (area / (w * h) < 0.75))[0]
    inner = np.nonzero(squarish & (area > 6) & (area / (w * h) > 0.45))[0]
    found = []
    for i in outer:
        near = np.hypot(*(center[inner] - center[i]).T) < 0.13 * size[i]
        ratio = size[inner] / size[i]
        if np.any(near & (ratio > 0.25) & (ratio < 0.62) & (inner != i)):
            found.append(i)
    found = sorted(found, key=lambda i: -size[i])[:10]
    sets = []
    for four in combinations(found, 4):
        p, s = center[list(four)], size[list(four)]
        if s.max() > 2.2 * s.min():
            continue
        c = p - p.mean(0)
        p = p[np.argsort(np.arctan2(c[:, 1], c[:, 0]))]  # 화면에서 시계 방향
        side = np.roll(p, -1, 0) - p
        turn = side[:, 0] * np.roll(side, -1, 0)[:, 1] - side[:, 1] * np.roll(side, -1, 0)[:, 0]
        if (turn <= 0).any():
            continue
        spread = 0.5 * abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
        sets.append((spread, (p + 0.5) / k))
    sets.sort(key=lambda t: -t[0])
    return [p for _, p in sets]


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """src 네 점을 dst 네 점으로 옮기는 원근 변환의 계수 8개."""
    rows, right = [], []
    for (x, y), (u, v) in zip(src, dst):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        right += [u, v]
    return np.linalg.solve(np.array(rows, float), np.array(right, float))


def rectify(gray: Image.Image, corners: np.ndarray, target: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """corners(사진의 네 점)를 target(편 종이의 네 점)에 맞춰 편다."""
    k = np.linalg.norm(corners[1] - corners[0]) / np.linalg.norm(target[1] - target[0])
    if k > 1.6:  # 큰 사진을 줄일 때 가는 획이 끊기지 않게
        gray = gray.filter(ImageFilter.GaussianBlur(0.35 * k))
    return gray.transform(size, Image.Transform.PERSPECTIVE, homography(target, corners).tolist(), Image.Resampling.BICUBIC, fillcolor=255)


def ink_level(flat: np.ndarray) -> float:
    """이 종이에서 잉크로 볼 밝기의 위쪽 끝. 옅은 볼펜이면 높게, 진한 펜이면 낮게 잡는다."""
    dark = flat[flat < 0.7]
    if len(dark) < 200:
        return 0.7
    return float(np.clip((1.0 + np.percentile(dark, 25)) / 2, 0.55, 0.76))


def _ring(m: np.ndarray) -> list[np.ndarray]:
    """각 픽셀의 이웃 여덟(위에서부터 시계 방향)."""
    p = np.pad(m, 1)
    return [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]


def skeleton(mask: np.ndarray) -> np.ndarray:
    """잉크를 한 픽셀 굵기의 뼈대로 깎는다(Zhang-Suen)."""
    m = mask.astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            n = _ring(m)
            total = sum(n)
            turns = sum((a == 0) & (b == 1) for a, b in zip(n, n[1:] + n[:1]))
            if step == 0:
                side = (n[0] * n[2] * n[4] == 0) & (n[2] * n[4] * n[6] == 0)
            else:
                side = (n[0] * n[2] * n[6] == 0) & (n[0] * n[4] * n[6] == 0)
            drop = (m == 1) & (total >= 2) & (total <= 6) & (turns == 1) & side
            if drop.any():
                m[drop] = 0
                changed = True
        if not changed:
            return m.astype(bool)


def _graph(bone: np.ndarray) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """뼈대 픽셀의 이웃 관계. 모서리로도 이어진 대각선은 빼서 갈림길이 부풀지 않게 한다."""
    on = set(zip(*(a.tolist() for a in np.nonzero(bone))))
    out = {}
    for y, x in on:
        near = [(y + dy, x + dx) for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)) if (y + dy, x + dx) in on]
        near += [(y + dy, x + dx) for dy, dx in ((1, 1), (1, -1), (-1, -1), (-1, 1))
                 if (y + dy, x + dx) in on and (y + dy, x) not in on and (y, x + dx) not in on]
        out[y, x] = sorted(near)
    return out


def _edges(graph) -> tuple[list[list[tuple[float, float]]], list[tuple[int, int]], list[np.ndarray]]:
    """갈림길과 끝점 사이의 길들. (길, 양 끝 마디 번호, 마디 위치)."""
    node_of: dict[tuple[int, int], int] = {}
    nodes: list[np.ndarray] = []
    special = [p for p, n in graph.items() if len(n) != 2]
    for p in sorted(special):
        if p in node_of:
            continue
        group, stack = [], [p]
        node_of[p] = len(nodes)
        while stack:
            q = stack.pop()
            group.append(q)
            for r in graph[q]:
                if r not in node_of and len(graph[r]) > 2 and len(graph[q]) > 2:
                    node_of[r] = len(nodes)
                    stack.append(r)
        nodes.append(np.mean(group, axis=0))
    paths, ends, seen = [], [], set()
    for p in sorted(node_of):
        for q in graph[p]:
            if (p, q) in seen or node_of.get(q) == node_of[p]:
                continue
            path, before, here = [p], p, q
            seen.add((p, q))
            while here not in node_of:
                path.append(here)
                a, b = graph[here]
                before, here = here, (b if a == before else a)
            path.append(here)
            seen.add((here, before))
            paths.append(path)
            ends.append((node_of[p], node_of[here]))
    walked = {p for path in paths for p in path} | set(node_of)
    for p in sorted(graph):  # 마디가 없는 고리(ㅇ)
        if p in walked:
            continue
        path, before, here = [p], p, graph[p][0]
        while here != p:
            path.append(here)
            a, b = graph[here]
            before, here = here, (b if a == before else a)
        path.append(p)
        walked.update(path)
        nodes.append(np.array(p, float))
        paths.append(path)
        ends.append((len(nodes) - 1, len(nodes) - 1))
    return paths, ends, nodes


def trace(mask: np.ndarray) -> list[np.ndarray]:
    """잉크 한 덩이(또는 여럿)를 획으로 바꾼다. 획은 (x, y, 굵기) 점들이고 굵기의 단위는 px 이다.

    갈림길에서는 가장 곧게 이어지는 둘을 한 획으로 본다. 사람이 획을 긋는 방식과 대체로 같다.
    """
    bone = skeleton(mask)
    if not bone.any():
        return []
    width = max(2.0, float(mask.sum()) / max(1, int(bone.sum())))
    paths, ends, nodes = _edges(_graph(bone))
    lines = [np.array([nodes[a], *map(np.array, p[1:-1]), nodes[b]], float) for p, (a, b) in zip(paths, ends)]
    length = [float(np.hypot(*np.diff(q, axis=0).T).sum()) for q in lines]
    degree = np.bincount(np.array(ends).ravel(), minlength=len(nodes)) if ends else np.zeros(len(nodes), int)
    # 펜 굵기만 한 잔가지는 획이 아니라 깎다 남은 것이다.
    alive = [not (length[i] < 0.9 * width and (degree[a] == 1) != (degree[b] == 1)) for i, (a, b) in enumerate(ends)]
    if not any(alive):
        alive = [True] * len(ends)

    def heading(i: int, at_start: bool) -> np.ndarray:
        q = lines[i] if at_start else lines[i][::-1]
        far = np.nonzero(np.hypot(*(q - q[0]).T) >= 1.6 * width)[0]
        d = q[far[0] if len(far) else -1] - q[0]
        return d / max(1e-6, float(np.hypot(*d)))

    partner: dict[tuple[int, bool], tuple[int, bool]] = {}
    for node in range(len(nodes)):
        tips = [(i, s) for i, (a, b) in enumerate(ends) if alive[i] for s, n in ((True, a), (False, b)) if n == node]
        pairs = sorted((float(heading(*a) @ heading(*b)), a, b) for a, b in combinations(tips, 2))
        for cos, a, b in pairs:
            limit = -0.2 if len(tips) == 2 else -0.62
            if len(tips) != 2 and cos > limit:
                break
            if a not in partner and b not in partner:
                partner[a], partner[b] = b, a
    strokes, used = [], set()

    def follow(i: int, start: bool) -> list[np.ndarray]:
        out = []
        while i not in used:
            used.add(i)
            out.append(lines[i] if start else lines[i][::-1])
            nxt = partner.get((i, not start))
            if nxt is None:
                break
            i, start = nxt
        return out

    order = [(i, s) for i in range(len(lines)) if alive[i] for s in (True, False) if (i, s) not in partner]
    for i, s in order + [(i, True) for i in range(len(lines)) if alive[i]]:
        if i in used:
            continue
        chain = follow(i, s)
        strokes.append(np.concatenate([chain[0], *[c[1:] for c in chain[1:]]]))
    # 어디에도 이어지지 않은 마디는 콕 찍은 점이다(느낌표의 점, 짧은 ㅎ 꼭지).
    strokes += [np.array([c, c + (0.0, 0.5)]) for n, c in enumerate(nodes) if degree[n] == 0]
    return [_finish(q, mask, width) for q in strokes]


def _finish(q: np.ndarray, mask: np.ndarray, width: float) -> np.ndarray:
    """픽셀 계단을 펴고, 점마다 굵기를 재고, 쓰는 방향(위→아래, 왼쪽→오른쪽)으로 돌려 놓는다."""
    closed = len(q) > 8 and np.hypot(*(q[0] - q[-1])) < 1.0
    if closed:  # 고리는 위쪽에서 시작한다
        k = int(np.argmin(q[:-1, 0]))
        q = np.vstack([q[k:-1], q[: k + 1]])
    elif q[-1].sum() < q[0].sum():
        q = q[::-1]
    t = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    keep = np.r_[True, np.diff(t) > 1e-6]
    q, t = q[keep], t[keep]
    if len(q) < 2:
        q, t = np.vstack([q, q + (0.0, 0.5)]), np.array([0.0, 0.5])
    n = max(2, int(t[-1]) + 1)
    u = np.linspace(0, t[-1], n)
    q = np.stack([np.interp(u, t, q[:, 0]), np.interp(u, t, q[:, 1])], 1)
    r = min(int(round(0.3 * width)), (n - 1) // 2)
    if r > 0:
        kernel = np.hanning(2 * r + 3)[1:-1]
        kernel /= kernel.sum()
        # 끝점을 중심으로 뒤집어 덧대면 끝이 줄어들지 않는다
        pad = np.vstack([q[-1 - r : -1], q, q[1 : r + 1]]) if closed else np.vstack([2 * q[0] - q[r:0:-1], q, 2 * q[-1] - q[-2 : -r - 2 : -1]])
        q = np.stack([np.convolve(pad[:, k], kernel, "valid") for k in (0, 1)], 1)
    near = np.pad(mask, 1)
    rim = near & ~(np.roll(near, 1, 0) & np.roll(near, -1, 0) & np.roll(near, 1, 1) & np.roll(near, -1, 1))
    edge = np.argwhere(rim) - 1.0
    gap = np.sqrt(((q[:, None] - edge[None]) ** 2).sum(-1).min(1)) + 0.5 if len(edge) else np.full(len(q), width / 2)
    thick = np.convolve(np.pad(gap * 2, 4, mode="edge"), np.ones(9) / 9, "valid")
    step = max(1, int(round(0.25 * width)))
    pick = np.unique(np.r_[np.arange(0, len(q), step), len(q) - 1])
    return np.c_[q[pick, 1], q[pick, 0], thick[pick]]
