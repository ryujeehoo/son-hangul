"""글씨 스타일. 하나를 골라 쓰거나(--style), 모두 써서 나란히 견줘 본다(--versions)."""

from __future__ import annotations

from dataclasses import dataclass, replace

from PIL import Image

from .habits import Habits
from .ink import Pen, get_pen
from .page import Page, PageOptions, render_page
from .render import HandStyle


@dataclass(frozen=True)
class Style:
    """글씨 스타일. None 인 값은 사용자가 고른 값을 그대로 쓴다."""

    key: str
    name: str
    font: str | None = None
    messiness: float | None = None
    wobble: float | None = None
    habits: Habits | None = None
    pen: str | None = None
    line_height: float | None = None


# 나란히 놓았을 때 차이가 보이도록 버릇을 --habit 의 기본 세기보다 세게 준다.
STYLES: dict[str, Style] = {
    s.key: s
    for s in [
        Style("basic", "기본"),
        Style("neat", "단정하게", messiness=0.3, wobble=0.0),
        # 줄과 크기는 일정하고 획만 조금씩 다른 글씨. 회사 편지처럼 격식 있는 글에 맞춘다.
        Style("jeongja", "정자 펜글씨", font="jeongja", messiness=1.3, wobble=0.5, line_height=1.75),
        Style("brush", "붓글씨", font="butgeulssi", messiness=1.6, wobble=0.5, line_height=1.75),
        Style("casual", "편하게 흘려서", messiness=2.8, wobble=2.2),
        Style("slanted", "오른쪽으로 눕혀서", habits=Habits(slant=0.32)),
        Style("narrow", "길쭉하게", habits=Habits(width=0.76)),
        Style("fountain", "만년필로", pen="fountain"),
        Style("big-cho", "자음을 크게", habits=Habits(cho=1.35, vowel=0.92)),
        Style("small-vowel", "모음을 짧게", habits=Habits(vowel_v=0.62, vowel_h=0.70)),
    ]
}


def apply_style(key: str, style: HandStyle, pen: Pen) -> tuple[HandStyle, Pen]:
    """스타일이 정해 둔 값만 바꾸고 나머지는 그대로 둔다."""
    s = STYLES[key]
    given = {k: getattr(s, k) for k in ("font", "messiness", "wobble", "habits", "line_height")}
    return replace(style, **{k: v for k, v in given.items() if v is not None}), get_pen(s.pen) if s.pen else pen


def render_versions(content, style: HandStyle, pen: Pen, options: PageOptions) -> list[tuple[str, str, Page]]:
    out = []
    for i, s in enumerate(STYLES.values()):
        st, used_pen = apply_style(s.key, style, pen)
        st = replace(st, seed=None if style.seed is None else style.seed + i * 101)  # 버전마다 새로 쓴 것처럼
        out.append((s.key, s.name, render_page(content, st, used_pen, options)))
    return out


def contact_sheet(items: list[tuple[str, str, Page]], columns: int = 2, cell: int = 900) -> Image.Image:
    """번호와 이름을 붙여 한 장에 모은다."""
    label_h, gap = 64, 14
    tiles = []
    for i, (_, name, page) in enumerate(items, start=1):
        img = page.image
        if img.mode == "RGBA":
            white = Image.new("RGB", img.size, (255, 255, 255))
            white.paste(img, mask=img.getchannel("A"))
            img = white
        img = img.resize((cell, max(1, round(img.height * cell / img.width))), Image.Resampling.LANCZOS)
        label = render_page(
            f"{i}. {name}", HandStyle(font="nanum-pen", size=38, seed=1, messiness=0, wobble=0), get_pen("gel"),
            PageOptions(width=cell, height=label_h, paper="blank", margin=(10, 10, 0, 14), fit=False),
        ).image
        tile = Image.new("RGB", (cell, label_h + img.height), (255, 255, 255))
        tile.paste(label, (0, 0))
        tile.paste(img, (0, label_h))
        tiles.append(tile)
    rows = [tiles[i : i + columns] for i in range(0, len(tiles), columns)]
    width = columns * cell + (columns - 1) * gap
    sheet = Image.new("RGB", (width, sum(max(t.height for t in r) for r in rows) + gap * (len(rows) - 1)), (205, 205, 205))
    y = 0
    for r in rows:
        for c, t in enumerate(r):
            sheet.paste(t, (c * (cell + gap), y))
        y += max(t.height for t in r) + gap
    return sheet
