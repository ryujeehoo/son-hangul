"""내 글씨: 쓰기 종이에 쓴 글씨를 사진으로 받아 그 글씨체로 쓴다.

쓰기 종이는 세 장이다. 첫 장 120자에는 일상 글에 나오는 자모 자리(초성·중성·종성 × 글자 짜임)의 99.8% 가 들어 있어
나머지 글자는 이 자모를 모아 만든다. 둘째 장은 자주 쓰는 글자와 숫자, 셋째 장은 그다음으로 자주 쓰는 글자다.
많이 쓸수록 만든 글자가 줄고 쓴 글자가 그대로 나온다. 같은 장을 여러 번 쓰면 같은 글자도 쓸 때마다 더 달라진다.

글씨는 개인 정보다. 이 컴퓨터의 hands/ 에만 저장하고(저장소에 올라가지 않는다), 글씨 주인의 허락을 확인해야만 만든다.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import scan
from .config import data_root
from .errors import SonError
from .fonts import MY_PREFIX, PRINT_FONT, ensure_font
from .jamo import CHO, JONG, JUNG, decompose, layout_of

# 실제 글 6천여 줄과 카드 문장에 나오는 자모 자리를 세어 고른 글자들(docs/handwriting-analysis.md 7차).
SHEETS = (
    "은안길다눌헝이졌맥목셈고서게으내루륨혀습립원쇼동의받댓광좋듀붓낮례찮지될과팥되휘끝곧주짧보마모휩쌓바캬께뿅쓸흙깎따뚫줘봤"
    "처없탉쇄축표태톺뺨쓰꽥호트쫓꿰큰느파써앞킨품크추몇최또꾸땅짜묶쁘봬늦빠앉는니에요잃닮뒷하웹어퀘옛뇌을흰튀로한괌가쾅사문해",
    "시도를기아일수있나구만장리세말들오줄면음람대자그인델드라했신스적셔합늘었않운건든못생편진정분거부함날같제감잘것강두여비새"
    "더답려맙미때특겠전조많우까뜻올징님쓴개데네소결연르상키입름각았실손식무응중린번물선겨열위러0123456789.,!?~",
    "계카금토났작명화준른프셨온챙직덕심출객랍록며와성후버영경할래히림반귀담차머맞야행배웃발알저백움힘울형체참찾칭던너유매씀포"
    "국갈둔맺치등간언걸공산된청본민단복얼황류현였불끼력글채항료임달굴럼절렇레냈존터노씨승살년듬관낸희송설득넘타양탁꼼윤믿넉쪽",
)
SHEET_NOTES = ("꼭 써 주세요", "써 주시면 훨씬 비슷해집니다", "선택: 더 비슷하게 하고 싶을 때")
CONSENT = "이 글씨는 내가 쓴 것이거나, 쓴 사람에게 이 글씨로 카드를 만들어도 된다는 허락을 받았습니다."
FORMAT = 1

# 종이 위의 자리(mm). 바꾸면 이미 인쇄한 종이를 못 읽으므로 CODE_VERSION 도 올린다.
PAPER = (210.0, 297.0)
MARK = 9.0
MARKS = np.array([[14.5, 14.5], [195.5, 14.5], [195.5, 282.5], [14.5, 282.5]])
COLS, ROWS = 10, 12
CELL = (18.0, 19.4)
GRID = (15.0, 42.0)
BOX = 14.4
BOX_TOP = 4.0
CODE_VERSION = 1
CODE_AT, CODE_STEP, CODE_SIZE = (77.0, 14.5), 8.0, 5.0
PX = 10  # 펼친 종이의 해상도(px/mm)


@dataclass
class ScanReport:
    """사진 한 장에서 읽은 결과."""

    path: str
    sheet: int
    read: list[str] = field(default_factory=list)
    empty: list[str] = field(default_factory=list)
    crossed: list[str] = field(default_factory=list)
    misread: list[tuple[str, str]] = field(default_factory=list)  # (써야 할 글자, 판독기가 읽은 글자). 쓰지 않는다
    unsure: list[str] = field(default_factory=list)  # 판독기가 확인하지 못한 글자. 쓰기는 하지만 눈으로 봐야 한다

    def describe(self) -> str:
        lines = [f"{self.sheet + 1}번째 장, {len(self.read)}자를 배웠습니다."]
        if self.empty:
            lines.append("  빈칸: " + " ".join(self.empty))
        if self.crossed:
            lines.append("  까맣게 칠해 뺀 칸: " + " ".join(self.crossed))
        if self.misread:
            lines.append("  다른 글자로 읽혀 뺐습니다: " + ", ".join(f"{a}(→{b})" for a, b in self.misread))
            lines.append("    제대로 쓴 글자인데 빠졌다면 '그대로 배울 글자'(--keep)에 적어 다시 넣으세요: " + "".join(a for a, _ in self.misread))
        if self.unsure:
            lines.append("  기계가 확인하지 못했습니다. 확인 그림의 노란 칸을 봐 주세요: " + " ".join(self.unsure))
        if len(self.misread) * 3 > len(self.misread) + len(self.read):
            lines.append("  빠진 글자가 많습니다. 사진이 흐리거나 어두운 것 같으니 다시 찍어 올리는 것이 좋습니다.")
        return "\n".join(lines)


def is_mine(font: str) -> bool:
    return font.startswith(MY_PREFIX)


def hands_dir() -> Path:
    return data_root() / "hands"


def check_name(name: str) -> str:
    name = name.strip()
    if not re.fullmatch(r"[0-9A-Za-z가-힣_-]{1,30}", name):
        raise SonError(f"글씨 이름은 한글, 영문, 숫자, -, _ 로 30자까지 쓸 수 있습니다: {name!r}")
    return name


def hand_path(name: str) -> Path:
    return hands_dir() / f"{check_name(name)}.json"


def list_hands() -> list[str]:
    return sorted(p.stem for p in hands_dir().glob("*.json"))


# ── 쓰기 종이 ────────────────────────────────────────────


def _code(sheet: int) -> list[int]:
    bits = [CODE_VERSION & 1, sheet >> 1 & 1, sheet & 1]
    return [1, 0, *bits, 1 - sum(bits) % 2, 0, 1]


def cell_box(i: int) -> tuple[float, float]:
    """i 번째 칸의 네모 왼쪽 위(mm)."""
    r, c = divmod(i, COLS)
    return GRID[0] + c * CELL[0] + (CELL[0] - BOX) / 2, GRID[1] + r * CELL[1] + BOX_TOP


def draw_sheet(sheet: int, dpi: int = 300) -> Image.Image:
    """쓰기 종이 한 장(A4)."""
    k = dpi / 25.4
    im = Image.new("RGB", (round(PAPER[0] * k), round(PAPER[1] * k)), "white")
    d = ImageDraw.Draw(im)

    def rect(x, y, w, h, **kw):
        d.rectangle((x * k, y * k, (x + w) * k - 1, (y + h) * k - 1), **kw)

    for x, y in MARKS:
        for size, color in ((MARK, "black"), (MARK * 5 / 7, "white"), (MARK * 3 / 7, "black")):
            rect(x - size / 2, y - size / 2, size, size, fill=color)
    for i, bit in enumerate(_code(sheet)):
        x = CODE_AT[0] + i * CODE_STEP - CODE_SIZE / 2
        rect(x, CODE_AT[1] - CODE_SIZE / 2, CODE_SIZE, CODE_SIZE, fill="black" if bit else None,
             outline=None if bit else (205, 205, 205), width=2)
    path = str(ensure_font(PRINT_FONT))
    font = lambda mm: ImageFont.truetype(path, round(mm * k))
    d.text((24 * k, 22.5 * k), f"내 글씨 쓰기 종이 {sheet + 1}/{len(SHEETS)}  ({SHEET_NOTES[sheet]})", font=font(5.4), fill=(40, 40, 40))
    lines = [
        "칸 위의 글자를 평소 글씨로 칸 안에 쓰세요. 검은색이나 파란색 펜이 좋습니다. 잘못 쓴 칸은 새까맣게 칠하세요.",
        "여기 쓴 글씨로 카드를 만듭니다. 다른 분께 부탁할 때는 어디에 쓰이는지 먼저 알리고 허락을 받으세요.",
    ]
    for n, line in enumerate(lines):
        d.text((24 * k, (30.0 + 4.6 * n) * k), line, font=font(3.0), fill=(90, 90, 90))
    guide = font(3.5)
    for i, ch in enumerate(SHEETS[sheet]):
        x, y = cell_box(i)
        rect(x, y, BOX, BOX, outline=(196, 220, 240), width=max(1, round(0.2 * k)))
        d.text(((x + BOX / 2) * k, (y - 2.15) * k), ch, font=guide, fill=(110, 110, 110), anchor="mm")
    d.text((105 * k, 286 * k), "다 쓰면 네 귀퉁이의 네모가 모두 나오게, 그림자 없이 바로 위에서 찍어 주세요.", font=font(3.1), fill=(90, 90, 90), anchor="ms")
    return im


def save_sheets(path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        raise SonError("쓰기 종이는 PDF 로 저장합니다. 예: -o 쓰기종이.pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    pages = [draw_sheet(i) for i in range(len(SHEETS))]
    pages[0].save(path, "PDF", resolution=300, save_all=True, append_images=pages[1:])
    return path


# ── 사진 읽기 ────────────────────────────────────────────


def _read_code(flat: np.ndarray) -> int | None:
    """편 종이 위쪽의 네모 여덟 개에서 몇 번째 장인지 읽는다. 돌려 찍은 방향이면 None."""
    bits = []
    for i in range(8):
        x, y = (CODE_AT[0] + i * CODE_STEP) * PX, CODE_AT[1] * PX
        r = int(CODE_SIZE * 0.32 * PX)
        dark = float((flat[int(y) - r : int(y) + r, int(x) - r : int(x) + r] < 0.6).mean())
        if 0.3 < dark < 0.7:
            return None
        bits.append(int(dark >= 0.7))
    for sheet in range(len(SHEETS)):
        if bits == _code(sheet):
            return sheet
    return None


def open_sheet(path: str | Path) -> tuple[int, np.ndarray]:
    """사진을 반듯하게 펴고 (몇 번째 장, 종이=1 인 밝기)를 준다."""
    gray = scan.open_photo(path)
    sets = scan.find_markers(gray)
    size = (round(PAPER[0] * PX), round(PAPER[1] * PX))
    for corners in sets[:6]:
        for turn in range(4):
            page = scan.rectify(gray, np.roll(corners, -turn, axis=0), MARKS * PX, size)
            flat = scan.flatten_light(page, 12 * PX)
            sheet = _read_code(flat)
            if sheet is not None:
                return sheet, flat
    why = "네 귀퉁이의 네모를 찾지 못했습니다" if not sets else "몇 번째 장인지 읽지 못했습니다"
    raise SonError(f"{why}: {path}\n종이 전체가 나오게, 그림자 없이 바로 위에서 다시 찍어 주세요. 손이나 물건이 귀퉁이를 가리면 안 됩니다.")


def cut_cell(flat: np.ndarray, i: int, level: float) -> np.ndarray:
    """칸 하나의 잉크. 칸 밖에서 넘어온 옆 글자나 안내 글자는 뺀다."""
    x, y = cell_box(i)
    over = 1.2  # 칸을 조금 넘겨 쓴 획까지 본다
    x0, y0 = round((x - over) * PX), round((y - 0.2) * PX)
    x1, y1 = round((x + BOX + over) * PX), round((y + BOX + over) * PX)
    ink = flat[y0:y1, x0:x1] < level
    labels, count = scan.label(ink)
    if not count:
        return ink
    box, area = scan._boxes(labels, count)
    a, b = over * PX, (over + BOX) * PX
    top, bottom = 0.2 * PX, (0.2 + BOX) * PX
    middle = np.stack([box[:, 0] + box[:, 2], box[:, 1] + box[:, 3]], 1) / 2
    inside = (middle[:, 0] > a) & (middle[:, 0] < b) & (middle[:, 1] > top) & (middle[:, 1] < bottom)
    dense = flat[y0:y1, x0:x1]
    keep = inside & (area >= 0.035 * PX * PX)
    # 칸 선이 진하게 찍혀 남은 것: 선 위에 붙어 가늘고 길게 누운 덩어리
    thin = np.minimum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]) + 1 <= 0.45 * PX
    near = (np.abs(middle[:, 0] - a) < 4) | (np.abs(middle[:, 0] - b) < 4) | (np.abs(middle[:, 1] - top) < 4) | (np.abs(middle[:, 1] - bottom) < 4)
    keep &= ~(thin & near)
    for n in np.nonzero(keep)[0]:  # 연필 자국이나 그림자처럼 어디도 진하지 않은 것
        if dense[labels == n + 1].min() > level - 0.08:
            keep[n] = False
    return np.r_[False, keep][labels]


# ── 자모 나누기 ──────────────────────────────────────────


def _frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = points.min(0), points.max(0)
    return lo, np.maximum(hi - lo, 0.25 * float((hi - lo).max()) + 1e-6)


def _unit(points: np.ndarray) -> np.ndarray:
    lo, span = _frame(points)
    return (points - lo) / span


def _shape(strokes: list[np.ndarray]) -> np.ndarray:
    """크기와 자리를 지운 모양. 가운데가 0 이고 ㅡ 나 ㅣ 처럼 납작한 것도 부풀지 않는다."""
    p = np.concatenate([s[:, :2] for s in strokes])
    size = float(np.ptp(p, axis=0).max()) + 1e-6
    p = _spread(strokes, 0.06 * size)
    _, span = _frame(p)
    return (p - (p.min(0) + p.max(0)) / 2) / span


def _unlike(a: np.ndarray, b: np.ndarray) -> float:
    """두 모양이 다른 정도. 한쪽에만 있는 획(ㅏ 의 곁줄기)을 놓치지 않게 먼 점도 함께 본다."""
    far = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))
    return max(float(d.mean() + 0.5 * np.percentile(d, 95)) for d in (far.min(1), far.min(0)))


@lru_cache(maxsize=None)
def _models(r: int, name: str, lay: str, has: bool) -> tuple[np.ndarray, ...]:
    """그 덩어리가 보통 어떤 모양인지. 기본 글씨의 여러 글자에서 고루 모은다."""
    from .penbank import load_bank

    glyphs = load_bank()["glyphs"]
    found = []
    for ch in sorted(glyphs):
        q = decompose(ch)
        if not q:
            continue
        if lay == "m" and r == 0:  # "조" 덩어리는 "조" 를 통째로 본다
            if ch == name:
                found += [s["strokes"] for s in glyphs[ch] if s["split"]]
        elif q[r] == name and layout_of(q[1]) == ("v" if lay == "m" and r == 1 else lay) and bool(q[2]) == has:
            found += [_role(s, r) for s in glyphs[ch] if s["split"] and _role(s, r)][:3]
    if lay == "m" and not found:
        return _models(r, name, "v", has) if r == 2 else ()
    step = max(1, len(found) // 14)
    return tuple(_shape(f) for f in found[::step][:14])


def piece_gap(strokes: list[np.ndarray], r: int, name: str, lay: str, has: bool) -> float:
    """덩어리가 그 자모답지 않은 정도. 0.1 이면 아주 비슷하고 0.35 를 넘으면 획이 빠졌거나 딸려 온 것이다."""
    models = _models(r, name, lay, has)
    if not models or not strokes:
        return 1.0 if not strokes else 0.3
    me = _shape(strokes)
    return float(np.mean(sorted(_unlike(me, m) for m in models)[:2]))


def _spread(strokes: list[np.ndarray], step: float = 0.04) -> np.ndarray:
    """획 위에 고르게 놓은 점."""
    out = []
    for s in strokes:
        t = np.r_[0.0, np.cumsum(np.hypot(*np.diff(s[:, :2], axis=0).T))]
        u = np.linspace(0, t[-1], max(2, int(t[-1] / step) + 1))
        out.append(np.stack([np.interp(u, t, s[:, 0]), np.interp(u, t, s[:, 1])], 1))
    return np.concatenate(out)


def _apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a 의 점마다 b 까지의 가장 가까운 거리."""
    return np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min(1)


# ㅘ 는 ㅗ 와 ㅏ 처럼 두 부분이다. "좌"는 "조" 덩어리와 ㅏ 로 나눈다. ㅈ 과 ㅘ 로 나누면 ㅗ 가 어느 쪽인지
# 글자마다 달라져서, 자모를 모을 때 "누"와 ㅏ 가 만나는 것 같은 없는 글자가 생긴다.
_TWO = {"ㅘ": "ㅗㅏ", "ㅙ": "ㅗㅐ", "ㅚ": "ㅗㅣ", "ㅝ": "ㅜㅓ", "ㅞ": "ㅜㅔ", "ㅟ": "ㅜㅣ", "ㅢ": "ㅡㅣ"}


def pieces_of(ch: str) -> tuple[str, ...]:
    """글자를 이루는 덩어리의 이름. '한' → (ㅎ, ㅏ, ㄴ), '좌' → (조, ㅏ)."""
    cho, jung, jong = decompose(ch)
    if jung in _TWO:
        cho, jung = _join(cho, _TWO[jung][0]), _TWO[jung][1]
    return (cho, jung, jong) if jong else (cho, jung)


def _join(cho: str, jung: str) -> str:
    return chr(0xAC00 + (CHO.index(cho) * 21 + JUNG.index(jung)) * 28)


def _guides(ch: str) -> list[list[np.ndarray]]:
    """덩어리의 자리를 아는 본보기(기본 글씨). 나눌 때 견주기만 하고 획은 가져오지 않는다."""
    from .penbank import load_bank
    from .realhand import _part, compose_glyph

    glyphs = load_bank()["glyphs"]
    cho, jung, jong = decompose(ch)

    def dots(strokes) -> np.ndarray:
        return _spread([q[:, :2] for q in strokes])

    def whole(letter: str) -> list[dict]:
        found = [s for s in glyphs.get(letter, ()) if s["split"] and all(_part(s, r) for r in range(3 if decompose(letter)[2] else 2))]
        if len(found) < 3 and (made := compose_glyph(letter, glyphs)):
            found = [*found, made]
        return found[:8]

    out = []
    if jung in _TWO:  # "조" 와 "자" 의 ㅏ 를 좌우로 놓아 본보기를 만든다
        low, stand = _TWO[jung]
        bodies, stems = whole(_join(cho, low)), whole(_join("ㅇ", stand))
        ends = [s for v in (low, "ㅓ", "ㅏ") for s in whole(chr(ord(_join("ㅇ", v)) + JONG.index(jong)))][:8] if jong else []
        floor = 0.62 if jong else 1.0
        for n in range(min(6, len(bodies)) if stems and (ends or not jong) else 0):
            parts = [(dots(bodies[n]["strokes"]), (0.0, 0.12 * floor), (0.7, 0.95 * floor)),
                     (dots(_part(stems[n % len(stems)], 1)), (0.72, 0.0), (1.0, floor))]
            if jong:
                parts.append((dots(_part(ends[n % len(ends)], 2)), (0.25, 0.66), (0.95, 1.0)))
            out.append([_unit(q) * (np.array(b) - a) + a for q, a, b in parts])
        return out
    for s in whole(ch):
        lo, span = _frame(dots(s["strokes"]))
        out.append([(dots(_part(s, r)) - lo) / span for r in range(3 if jong else 2)])
    return out


def split_roles(ch: str, strokes: list[np.ndarray]) -> tuple[list[np.ndarray], tuple[int, int] | None]:
    """획을 초성·중성·종성 순서로 늘어놓고 (획, 나눈 자리)를 준다. 못 나누면 자리가 None.

    한 획이 두 자모에 걸치면(이어 쓴 "이" 따위) 그 자리에서 끊는다.
    """
    guides = _guides(ch)
    if not guides:
        return strokes, None
    lo, span = _frame(np.concatenate([s[:, :2] for s in strokes]))
    even = (_spread([s[:, :2] for s in strokes], 0.04 * float(span.max())) - lo) / span
    scored = []
    for parts in guides:
        parts = [p.copy() for p in parts]
        for _ in range(4):  # 본보기의 자모를 이 글씨의 자모 자리로 조금씩 옮긴다
            far = np.stack([_apart(even, p) for p in parts], 1)
            mine = far.argmin(1)
            for r, p in enumerate(parts):
                q = even[mine == r]
                if len(q) < 4:
                    continue
                (a, b), (c, e) = (p.min(0), p.max(0)), (q.min(0), q.max(0))
                scale = np.clip(np.where(b - a > 0.08, (e - c) / np.maximum(b - a, 0.08), 1.0), 0.7, 1.4)
                parts[r] = p + 0.6 * ((p - (a + b) / 2) * scale + (c + e) / 2 - p)
        gap = float(np.mean(_apart(even, np.concatenate(parts))) + np.mean(_apart(np.concatenate(parts), even)))
        scored.append((gap, parts))
    scored.sort(key=lambda t: t[0])
    best = scored[:3]
    roles = len(best[0][1])
    parts_of_stroke: list[tuple[np.ndarray, np.ndarray]] = []  # (획 토막, 자모마다의 평균 거리)
    marks: list[int] = []
    for s in strokes:
        cost = np.mean([np.stack([_apart((s[:, :2] - lo) / span, p) for p in parts], 1) for _, parts in best], 0)
        path = _steady(cost, s)
        cuts = [0, *(np.nonzero(np.diff(path))[0] + 1).tolist(), len(s)]
        for a, b in zip(cuts, cuts[1:]):
            part = s[a : min(len(s), b + 1)]
            if len(part) >= 2:
                parts_of_stroke.append((part, cost[a:b].mean(0)))
                marks.append(int(path[a]))
    names, (lay, has) = pieces_of(ch), (layout_of(decompose(ch)[1]), bool(decompose(ch)[2]))
    long = np.array([_reach(q) for q, _ in parts_of_stroke])
    long = long / long.sum()

    def judge(marks: list[int]) -> float:
        gaps = [piece_gap([q for (q, _), m in zip(parts_of_stroke, marks) if m == r], r, names[r], lay, has) for r in range(roles)]
        place = sum(float(c[m]) * w for (_, c), m, w in zip(parts_of_stroke, marks, long))
        return sum(gaps) + 1.5 * place

    # 획을 하나씩 다른 자모로 옮겨 보며, 떼어 낸 모양이 저마다 그 자모다워지는 쪽을 고른다.
    score = judge(marks)
    for _ in range(4):
        moved = False
        for n, (_, cost) in enumerate(parts_of_stroke):
            for r in np.argsort(cost).tolist()[:2]:
                if r == marks[n] or cost[r] > cost.min() + 0.3:
                    continue
                trial = [*marks[:n], r, *marks[n + 1 :]]
                if len(set(trial)) < roles:
                    continue
                new = judge(trial)
                if new < score - 0.02:
                    marks, score, moved = trial, new, True
        if not moved:
            break
    pieces = [[q for (q, _), m in zip(parts_of_stroke, marks) if m == r] for r in range(roles)]
    if any(sum(_reach(s) for s in p) < 0.06 * sum(_reach(s) for s in strokes) for p in pieces):
        return strokes, None
    first = len(pieces[0])
    return [s for p in pieces for s in p], (first, first + len(pieces[1]))


def _reach(s: np.ndarray) -> float:
    return float(np.hypot(*np.diff(s[:, :2], axis=0).T).sum())


def _steady(cost: np.ndarray, stroke: np.ndarray) -> np.ndarray:
    """획을 따라가며 어느 자모인지 정한다. 꺾이는 곳에서만 자모가 바뀔 수 있고, 곧은 획은 중간에서 끊지 않는다."""
    n, roles = cost.shape
    reach = 3
    turn = np.zeros(n)
    for i in range(1, n - 1):
        a = stroke[i, :2] - stroke[max(0, i - reach), :2]
        b = stroke[min(n - 1, i + reach), :2] - stroke[i, :2]
        size = float(np.hypot(*a) * np.hypot(*b))
        turn[i] = np.degrees(np.arccos(np.clip(float(a @ b) / size, -1, 1))) if size > 1e-9 else 0.0
    toll = np.where(turn > 40, 0.5, 4.0)
    total, back = cost[0].copy(), np.zeros((n, roles), int)
    for i in range(1, n):
        move = total[:, None] + toll[i] * (1 - np.eye(roles))
        back[i] = move.argmin(0)
        total = move.min(0) + cost[i]
    out = [int(total.argmin())]
    for i in range(n - 1, 0, -1):
        out.append(int(back[i, out[-1]]))
    return np.array(out[::-1])


# ── 글씨 만들기 ──────────────────────────────────────────

ODD = 0.35  # 자모 하나라도 이만큼 그 자모답지 않으면 다른 글자를 쓴 것으로 본다
# 한 글자씩 읽힐 때의 (굵기, 폭, 기울기). 하나라도 맞게 읽히면 확인된 것이다. 자모 하나만 다른 글자를 일부러 넣어
# 460번 시험했을 때 틀린 글자가 확인된 적은 없다.
_LOOKS = ((0.05, 1.0, 0.0), (0.08, 1.0, 0.0), (0.065, 1.25, 0.0), (0.065, 0.8, 0.0), (0.06, 1.0, 0.12), (0.06, 1.0, -0.12))


def verify(ch: str, strokes: list[np.ndarray], split) -> tuple[str, str]:
    """쓴 글자가 정말 그 글자인지 본다. ('ok' | 'misread' | 'unsure', 판독기가 읽은 것)"""
    from .proof import draw, read
    from .render import PlacedGlyph

    height = max(1e-6, float(np.ptp(np.concatenate(strokes)[:, 1])))
    seen: dict[str, int] = {}
    for nib, wide, lean in _LOOKS:
        q = [np.c_[(s[:, 0] * wide - lean * s[:, 1]) / height * 56, s[:, 1] / height * 56, np.ones(len(s))] for s in strokes]
        text = "".join(c for c in read(draw([PlacedGlyph(ch, [a[:, :2] for a in q], q, 0, False)], 56.0, nib)) if c.isalnum())
        if text == ch:
            return "ok", ch
        if len(text) == 1 and decompose(text):
            seen[text] = seen.get(text, 0) + 1
    other = max(seen, key=seen.get, default="")
    if other and seen[other] >= 4:
        return "misread", other
    if split:
        shape = layout_of(decompose(ch)[1]), bool(decompose(ch)[2])
        whole = {"strokes": strokes, "split": split}
        if max(piece_gap(_role(whole, r), r, name, *shape) for r, name in enumerate(pieces_of(ch))) > ODD:
            return "misread", other or "?"
    return "unsure", other


def read_photo(path: str | Path, keep: str = "") -> tuple[ScanReport, list[tuple[str, dict]]]:
    """사진 한 장에서 (보고, [(글자, 표본)])을 얻는다. 표본의 좌표는 아직 mm 이고 칸 가운데가 (0, 0) 이다."""
    sheet, flat = open_sheet(path)
    level = scan.ink_level(flat[int(GRID[1] * PX) : int((GRID[1] + ROWS * CELL[1]) * PX)])
    report, out = ScanReport(str(path), sheet), []
    for i, ch in enumerate(SHEETS[sheet]):
        ink = cut_cell(flat, i, level)
        if ink.sum() < (0.12 if ch in ".," else 0.5) * PX * PX:
            report.empty.append(ch)
            continue
        ys, xs = np.nonzero(ink)
        if ink.sum() > 0.5 * np.ptp(ys) * np.ptp(xs) and ink.sum() > 0.25 * (BOX * PX) ** 2:
            report.crossed.append(ch)
            continue
        strokes = scan.trace(ink)
        middle = np.array([(1.2 + BOX / 2) * PX, (0.2 + BOX / 2) * PX])
        strokes = [np.c_[(s[:, :2] + 0.5 - middle) / PX, s[:, 2] / PX] for s in strokes]
        split, sure = None, True
        if decompose(ch):
            strokes, split = split_roles(ch, strokes)
            if ch not in keep:
                try:
                    state, other = verify(ch, strokes, split)
                except SonError:  # 판독기를 못 받았다. 까닭은 proof 가 한 번 알린다.
                    state, other = "unsure", ""
                if state == "misread":
                    report.misread.append((ch, other))
                    continue
                sure = state == "ok"
                if not sure:
                    report.unsure.append(ch)
        report.read.append(ch)
        out.append((ch, {"strokes": strokes, "split": split, "sure": sure}))
    return report, out


def _normalize(found: list[tuple[str, dict]]) -> dict[str, list[dict]]:
    """한 장의 표본을 글자 높이가 약 1 인 좌표로 바꾼다. 그 사람의 크기 차이와 오르내림은 남긴다."""
    tall = [float(np.ptp(np.concatenate(s["strokes"])[:, 1])) for ch, s in found if decompose(ch)]
    if len(tall) < 20:
        raise SonError(f"읽은 글자가 {len(tall)}개뿐입니다. 스무 글자 넘게 쓴 종이를 다시 찍어 주세요.")
    height = float(np.median(tall))
    middle = float(np.median([np.concatenate(s["strokes"])[:, 1].min() + np.concatenate(s["strokes"])[:, 1].max()
                              for ch, s in found if decompose(ch)])) / 2
    thick = float(np.median(np.concatenate([q[:, 2] for _, s in found for q in s["strokes"]])))
    out: dict[str, list[dict]] = {}
    for ch, s in found:
        left = min(float(q[:, 0].min()) for q in s["strokes"])
        if not decompose(ch):
            strokes = _place(ch, s["strokes"], height, thick)
            if strokes:
                out.setdefault(ch, []).append({"strokes": strokes, "split": None, "sure": True})
            continue
        strokes = [
            np.c_[(q[:, 0] - left) / height, (q[:, 1] - middle) / height, np.clip(q[:, 2] / thick, 0.75, 1.3)] for q in s["strokes"]
        ]
        out.setdefault(ch, []).append({"strokes": strokes, "split": s["split"], "sure": s["sure"]})
    return out


def _grade(glyphs: dict[str, list[dict]]) -> None:
    """표본마다 덩어리의 품질(작을수록 온전함)을 매겨 s["gaps"] 에 적는다.

    기본 글씨의 그 자모와 얼마나 비슷한지에, 이 사람이 쓴 다른 같은 자모들과 유난히 다른 정도를 더한다.
    """
    groups: dict[tuple[int, str], list[tuple[dict, int, np.ndarray]]] = {}
    for ch, samples in glyphs.items():
        for s in samples:
            s["gaps"] = []
            if not s["split"]:
                continue
            names, lay = pieces_of(ch), layout_of(decompose(ch)[1])
            for r, name in enumerate(names):
                part = [np.asarray(q, float) for q in _role(s, r)]
                s["gaps"].append(piece_gap(part, r, name, lay, len(names) == 3))
                groups.setdefault((r, name), []).append((s, r, _shape(part)))
    for group in groups.values():
        if len(group) < 4:
            continue
        far = np.zeros((len(group), len(group)))
        for i, j in combinations(range(len(group)), 2):
            far[i, j] = far[j, i] = _unlike(group[i][2], group[j][2])
        usual = np.sort(far, 1)[:, 1 : max(3, len(group) // 2)].mean(1)  # 비슷한 짝들과의 거리(쓰는 법이 두 가지인 사람도 있다)
        for (s, r, _), extra in zip(group, usual - np.median(usual)):
            s["gaps"][r] += 1.5 * max(0.0, float(extra))
    for samples in glyphs.values():
        for s in samples:
            s["gaps"] = [round(g + (0.0 if s["sure"] else 0.1), 3) for g in s["gaps"]]  # 확인 못 한 글자는 재료로 뒤에 쓴다


def _place(ch: str, strokes: list[np.ndarray], height: float, thick: float) -> list[np.ndarray]:
    """숫자와 문장부호를 줄에 맞는 자리에 놓는다. 칸 안 어디에 썼는지는 믿을 수 없다."""
    p = np.concatenate(strokes)[:, :2]
    lo, hi = p.min(0), p.max(0)
    tall = float(hi[1] - lo[1]) / height
    if ch in ".,":
        k, low, high = min(1.0, 0.24 / max(tall, 1e-6)), 0.0, 0.45 + (0.1 if ch == "," else 0.0)
    elif ch == "~":
        k, low, high = min(1.0, 0.6 / max(float(hi[0] - lo[0]) / height, 1e-6)), 0.0, 0.0
    else:  # 숫자, 느낌표, 물음표: 한글보다 조금 작게 줄 가운데에
        k, low, high = float(np.clip(tall, 0.6, 0.8)) / max(tall, 1e-6), 0.0, 0.0
    middle = (lo + hi) / 2
    down = high - tall * k / 2 if ch in ".," else low
    return [np.c_[(q[:, 0] - lo[0]) / height * k, (q[:, 1] - middle[1]) / height * k + down, np.clip(q[:, 2] / thick, 0.75, 1.3)] for q in strokes]


def add_photos(name: str, photos: list[str | Path], *, consent: bool, fresh: bool = False, keep: str = "") -> tuple[Path, list[ScanReport]]:
    """사진들을 읽어 글씨를 만들거나 이미 있는 글씨에 보탠다."""
    path = hand_path(name)
    if not consent:
        raise SonError(f"글씨 주인의 허락을 확인해야 합니다: {CONSENT}\n맞으면 --consent 를 붙여 다시 실행하세요.")
    if not photos:
        raise SonError("쓰기 종이를 찍은 사진이 필요합니다.")
    old = {} if fresh or not path.is_file() else json.loads(path.read_text(encoding="utf-8"))["glyphs"]
    glyphs = {ch: list(v) for ch, v in old.items()}
    reports = []
    for photo in photos:
        report, found = read_photo(photo, keep)
        reports.append(report)
        for ch, samples in _normalize(found).items():
            for s in samples:
                item = {"split": s["split"], "sure": s["sure"], "strokes": [np.round(q, 3).tolist() for q in s["strokes"]]}
                if all(item["strokes"] != old["strokes"] for old in glyphs.setdefault(ch, [])):  # 같은 사진을 두 번 올려도 겹치지 않게
                    glyphs[ch].append(item)
    _save(path, glyphs, {"text": CONSENT, "date": date.today().isoformat()})
    return path, reports


def _save(path: Path, glyphs: dict, consent: dict) -> None:
    _grade(glyphs)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"format": FORMAT, "name": path.stem, "consent": consent, "glyphs": glyphs}
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)
    _LOADED.pop(path.stem, None)


def drop_letters(name: str, letters: str) -> list[str]:
    """잘못 배운 글자를 지운다. 지운 글자는 다른 글자의 자모를 모아 쓴다."""
    path = hand_path(name)
    load_hand(name)
    data = json.loads(path.read_text(encoding="utf-8"))
    gone = [ch for ch in dict.fromkeys(letters) if data["glyphs"].pop(ch, None)]
    if gone:
        _save(path, data["glyphs"], data["consent"])
    return gone


def check_image(name: str) -> Image.Image:
    """배운 글자를 모두 보여 주는 그림. 왼쪽 위 작은 글자와 다르게 보이면 지워야 한다. 확인 못 한 글자는 노란 칸이다."""
    glyphs = load_hand(name)["glyphs"].written
    size, cols = 92, 16
    items = [(ch, s) for ch in sorted(glyphs, key=lambda c: (all(s["sure"] for s in glyphs[c]), c)) for s in glyphs[ch]]
    im = Image.new("RGB", (cols * size, -(-len(items) // cols) * size), "white")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(str(ensure_font(PRINT_FONT)), 17)
    for n, (ch, s) in enumerate(items):
        x, y = n % cols * size, n // cols * size
        d.rectangle((x, y, x + size - 1, y + size - 1), fill=None if s["sure"] else (255, 240, 190), outline=(215, 215, 215))
        d.text((x + 5, y + 3), ch, font=font, fill=(200, 60, 40))
        p = np.concatenate(s["strokes"])
        dx = x + size / 2 + 4 - (p[:, 0].min() + p[:, 0].max()) / 2 * 52
        for q in s["strokes"]:
            d.line([(dx + a * 52, y + size / 2 + 8 + b * 52) for a, b, _ in q], fill=(25, 25, 35), width=3, joint="curve")
    return im


def borrowed(name: str, text: str) -> list[str]:
    """이 글씨로 쓸 수 없어 폰트로 대신하게 되는 글자."""
    glyphs = load_hand(name)["glyphs"]
    return [ch for ch in dict.fromkeys(text) if (decompose(ch) or ch.isascii() and ch.isalnum()) and not glyphs.get(ch)]


def digits_missing(name: str) -> bool:
    return any(ch not in load_hand(name)["glyphs"].written for ch in "0123456789")


def delete_hand(name: str) -> Path:
    path = hand_path(name)
    if not path.is_file():
        raise SonError(f"그런 글씨가 없습니다: {name}")
    path.unlink()
    check_path(name).unlink(missing_ok=True)  # 확인 그림에도 글씨가 남아 있다
    _LOADED.pop(path.stem, None)
    return path


def check_path(name: str) -> Path:
    path = hand_path(name)
    return path.with_name(path.stem + "_확인.png")


# ── 글씨 쓰기 ────────────────────────────────────────────

_LOADED: dict[str, tuple[float, dict]] = {}


@dataclass
class Piece:
    strokes: list[np.ndarray]
    of: str  # 이 덩어리를 떼어 온 글자
    gap: float


class Glyphs(dict):
    """쓴 글자는 그대로, 안 쓴 글자는 덩어리를 모아 그때그때 만든다."""

    def __init__(self, written: dict[str, list[dict]]):
        super().__init__(written)
        self.written = written
        self.ready: dict[str, list[dict]] = {}
        self.pieces: dict[tuple[int, str], list[Piece]] = {}
        for ch, samples in written.items():
            if not decompose(ch):
                continue
            names = pieces_of(ch)
            for s in samples:
                if not s["split"]:
                    continue
                for r, name in enumerate(names):
                    self.pieces.setdefault((r, name), []).append(Piece(_role(s, r), ch, s["gaps"][r]))
                if layout_of(decompose(ch)[1]) == "h":  # "조" 는 "좌" 의 왼쪽이 된다
                    body = _join(*decompose(ch)[:2])
                    self.pieces.setdefault((0, body), []).append(Piece(_role(s, 0) + _role(s, 1), ch, max(s["gaps"][:2])))

    def get(self, ch, default=None):
        if ch not in self.ready:
            self.ready[ch] = self._prepare(ch)
        return self.ready[ch] or default

    def _prepare(self, ch: str) -> list[dict]:
        written = self.written.get(ch, [])
        if ch.isdigit() and not written:
            from .realhand import digit_samples

            return digit_samples().get(ch, [])
        if not decompose(ch):
            return written
        if not written:
            return build(ch, self, 6)
        return written + vary(ch, self, 4 - len(written))


def _role(sample: dict, r: int) -> list[np.ndarray]:
    from .realhand import _part

    return _part(sample, r)


ROUGH = 0.3  # 이보다 그 자모답지 않은 덩어리는 다른 것이 있으면 쓰지 않는다


def _worthy(found: list[Piece], fit) -> list[Piece]:
    """재료로 쓸 덩어리. 모양이 온전한 것 가운데 짜임이 가장 가까운 것들."""
    good = [p for p in found if p.gap <= ROUGH] or [min(found, key=lambda p: p.gap)]
    best = max(fit(p.of) for p in good)
    return sorted((p for p in good if fit(p.of) == best), key=lambda p: p.gap)


# 쓴 적이 없으면(또는 판독에서 빠졌으면) 낱자 둘을 나란히 붙여 만드는 자모
_PAIRS = {
    "ㄲ": "ㄱㄱ", "ㄸ": "ㄷㄷ", "ㅃ": "ㅂㅂ", "ㅆ": "ㅅㅅ", "ㅉ": "ㅈㅈ", "ㄳ": "ㄱㅅ", "ㄵ": "ㄴㅈ", "ㄶ": "ㄴㅎ", "ㄺ": "ㄹㄱ",
    "ㄻ": "ㄹㅁ", "ㄼ": "ㄹㅂ", "ㄽ": "ㄹㅅ", "ㄾ": "ㄹㅌ", "ㄿ": "ㄹㅍ", "ㅀ": "ㄹㅎ", "ㅄ": "ㅂㅅ",
}


def _pair(r: int, name: str, ch: str, glyphs: Glyphs) -> list[Piece]:
    from .realhand import _bbox

    strokes = []
    for side, single in enumerate(_PAIRS[name]):
        found = [p for p in glyphs.pieces.get((r, single), ()) if p.gap <= ROUGH]
        if not found:
            return []
        lo, hi = _bbox((best := min(found, key=lambda p: (p.gap, p.of))).strokes)
        k = np.array([0.46, 1.0]) / np.maximum(hi - lo, 0.08)
        strokes += [np.c_[(s[:, :2] - lo) * k + (0.54 * side, 0.0), s[:, 2]] for s in best.strokes]
    return [Piece(strokes, ch, ROUGH)]


def build(ch: str, glyphs: Glyphs, count: int) -> list[dict]:
    """쓴 덩어리를 모아 글자를 만든다. 짜임이 같은 글자를 바탕으로 삼아 자리와 크기를 물려받는다."""
    from .realhand import _bbox

    def shape(c: str) -> tuple[str, bool]:
        q = decompose(c)
        return layout_of(q[1]), bool(q[2])

    want, (lay, has) = pieces_of(ch), shape(ch)

    def fit(other: str) -> int:
        a, b = shape(other)
        return 4 * (a == lay and b == has) + 2 * (b == has) + (a == lay)

    donors = []
    for r, name in enumerate(want):
        found = sorted(glyphs.pieces.get((r, name), ()), key=lambda p: (-fit(p.of), p.gap))
        if not found and r == 0 and lay == "m":  # "조" 를 쓴 적이 없으면 그것부터 만든다
            found = [Piece(s["strokes"], name, 0.0) for s in glyphs.get(name) or ()]
        if not found and name in _PAIRS:
            found = _pair(r, name, ch, glyphs)
        if not found:
            return []
        donors.append(_worthy(found, fit))
    bases = []
    for other, samples in glyphs.written.items():
        if decompose(other) and shape(other) == (lay, has):
            keep = [a == b for a, b in zip(want, pieces_of(other))]
            same = sum(w * k for w, k in zip((1, 3, 2), keep))
            for n, s in enumerate(samples):
                if s["split"]:  # 물려받을 덩어리가 온전해야 바탕으로 쓴다
                    worst = max([g for g, k in zip(s["gaps"], keep) if k], default=0.0)
                    bases.append((3 * (worst > ROUGH) - same, round(sum(s["gaps"]), 3), other, n, s))
    if not bases:
        return []
    bases.sort(key=lambda t: t[:4])
    bases = [b for b in bases if b[0] <= bases[0][0] + 1][:count]
    out, seen = [], set()
    for n in range(count * 2):
        _, _, other, _, base = bases[n % len(bases)]
        strokes, split, used = [], [], [id(base)]
        for r, name in enumerate(pieces_of(other)):
            slot = _role(base, r)
            if name != want[r]:
                donor = donors[r][n % len(donors[r])]
                used.append(id(donor.strokes))
                (lo, hi), (a, b) = _bbox(slot), _bbox(donor.strokes)
                k = np.clip((hi - lo) / np.maximum(b - a, 0.08), 0.78, 1.25)
                slot = [np.c_[(s[:, :2] - (a + b) / 2) * k + (lo + hi) / 2, s[:, 2]] for s in donor.strokes]
            strokes += slot
            split.append(len(strokes))
        if tuple(used) in seen:
            continue
        seen.add(tuple(used))
        left = min(float(s[:, 0].min()) for s in strokes)
        out.append({"strokes": [s - (left, 0.0, 0.0) for s in strokes], "split": (split[0], split[1])})
        if len(out) == count:
            break
    return out


def vary(ch: str, glyphs: Glyphs, count: int) -> list[dict]:
    """한두 번만 쓴 글자가 도장처럼 똑같이 나오지 않게, 덩어리 하나를 이 사람이 다른 글자에 쓴 같은 자모로 바꾼 모양을 만든다."""
    from .realhand import _bbox

    names, shape = pieces_of(ch), (layout_of(decompose(ch)[1]), bool(decompose(ch)[2]))
    out: list[dict] = []
    options = []
    for n, base in enumerate(glyphs.written[ch]):
        for r, name in enumerate(names if base["split"] else ()):
            (lo, hi) = _bbox(_role(base, r))
            for p in glyphs.pieces.get((r, name), ()):
                q = decompose(p.of)
                if p.of == ch or (layout_of(q[1]), bool(q[2])) != shape or p.gap > 0.22:
                    continue
                a, b = _bbox(p.strokes)
                k = (hi - lo) / np.maximum(b - a, 0.08)
                if max(b - a) > 0.08 and (k[b - a > 0.15].max(initial=1) > 1.3 or k[b - a > 0.15].min(initial=1) < 0.77):
                    continue  # 크기가 많이 다르면 늘리거나 줄인 티가 난다
                options.append((round(p.gap, 3), n, r, p.of, base, p, np.clip(k, 0.77, 1.3)))
    used: set[int] = set()
    for _, _, r, _, base, p, k in sorted(options, key=lambda t: t[:4]):
        if len(out) >= count:
            break
        if r in used and len(used) < len({o[2] for o in options}):
            continue  # 되도록 서로 다른 덩어리를 바꾼다
        used.add(r)
        (lo, hi), (a, b) = _bbox(_role(base, r)), _bbox(p.strokes)
        parts = [_role(base, i) for i in range(len(names))]
        parts[r] = [np.c_[(s[:, :2] - (a + b) / 2) * k + (lo + hi) / 2, s[:, 2]] for s in p.strokes]
        strokes = [s for part in parts for s in part]
        left = min(float(s[:, 0].min()) for s in strokes)
        first = len(parts[0])
        out.append({"strokes": [s - (left, 0.0, 0.0) for s in strokes], "split": (first, first + len(parts[1]))})
    return out


def load_hand(name: str) -> dict:
    """저장한 글씨를 RealHand 가 쓰는 꼴(penbank.load_bank 와 같은 꼴)로 읽는다."""
    path = hand_path(name)
    if not path.is_file():
        have = ", ".join(list_hands()) or "없음"
        raise SonError(f"그런 글씨가 없습니다: {name} (있는 글씨: {have})\nhandwrite hand sheet 로 쓰기 종이를 만들어 시작하세요.")
    stamp = path.stat().st_mtime_ns
    if path.stem not in _LOADED or _LOADED[path.stem][0] != stamp:
        data = json.loads(path.read_text(encoding="utf-8"))
        written = {
            ch: [{"strokes": [np.array(q, float) for q in s["strokes"]], "split": tuple(s["split"]) if s["split"] else None, "gaps": s["gaps"], "sure": s["sure"]}
                 for s in samples] for ch, samples in data["glyphs"].items()
        }
        _LOADED[path.stem] = (stamp, {"glyphs": Glyphs(written), "weak": set(), "written": set(written)})
    return _LOADED[path.stem][1]
