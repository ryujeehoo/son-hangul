"""글씨 스타일. 하나를 골라 쓰거나(--style), 모두 써서 나란히 견줘 본다(--versions)."""

from __future__ import annotations

from dataclasses import replace

from PIL import Image

from .habits import Habits
from .ink import Pen, get_pen
from .page import Page, PageOptions, render_page
from .render import HandStyle

# 나란히 놓았을 때 차이가 보이도록 버릇을 --habit 의 기본 세기보다 세게 준다.
# (파일 이름, 설명, 흐트러짐, 줄 흔들림, 버릇 값, 펜). None 은 사용자가 고른 값을 그대로 쓴다.
VERSIONS: list[tuple[str, str, float | None, float | None, dict[str, float] | None, str | None]] = [
    ("basic", "기본", None, None, None, None),
    ("neat", "단정하게", 0.3, 0.0, None, None),
    ("casual", "편하게 흘려서", 2.8, 2.2, None, None),
    ("big-cho", "자음을 크게", None, None, {"cho": 1.35, "vowel": 0.92}, None),
    ("small-vowel", "모음을 짧게", None, None, {"vowel_v": 0.62, "vowel_h": 0.70}, None),
    ("slanted", "오른쪽으로 눕혀서", None, None, {"slant": 0.32}, None),
    ("narrow", "길쭉하게", None, None, {"width": 0.76}, None),
    ("fountain", "만년필로", None, None, None, "fountain"),
]


STYLES = {v[0]: v for v in VERSIONS}


def apply_style(key: str, style: HandStyle, pen: Pen) -> tuple[HandStyle, Pen]:
    """스타일이 정해 둔 값만 바꾸고 나머지는 그대로 둔다."""
    _, _, mess, wob, habit, pen_key = STYLES[key]
    return (
        replace(
            style,
            messiness=style.messiness if mess is None else mess,
            wobble=style.wobble if wob is None else wob,
            habits=style.habits if habit is None else replace(Habits(), **habit),
        ),
        get_pen(pen_key) if pen_key else pen,
    )


def render_versions(content, style: HandStyle, pen: Pen, options: PageOptions) -> list[tuple[str, str, Page]]:
    out = []
    for i, (key, name, *_) in enumerate(VERSIONS):
        st, used_pen = apply_style(key, style, pen)
        st = replace(st, seed=None if style.seed is None else style.seed + i * 101)  # 버전마다 새로 쓴 것처럼
        out.append((key, name, render_page(content, st, used_pen, options)))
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
