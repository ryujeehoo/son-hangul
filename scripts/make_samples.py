"""README 에 넣는 샘플을 다시 만든다: python scripts/make_samples.py

이름과 내용은 모두 지어낸 것이다. 실제 사람 정보를 넣지 않는다.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from sonhangul.export import normal_map, save_pdf
from sonhangul.fonts import FONTS
from sonhangul.habits import get_habits
from sonhangul.ink import PENS, get_pen
from sonhangul.page import PageOptions, letter, page_pixels, render_page
from sonhangul.render import HandStyle
from sonhangul.versions import STYLES, apply_style, contact_sheet, render_versions

OUT = Path(__file__).resolve().parent.parent / "docs" / "samples"


def stack(images: list[Image.Image], gap: int = 0, bg=(255, 255, 255)) -> Image.Image:
    w = max(i.width for i in images)
    h = sum(i.height for i in images) + gap * (len(images) - 1)
    sheet = Image.new("RGB", (w, h), bg)
    y = 0
    for im in images:
        sheet.paste(im.convert("RGB"), (0, y))
        y += im.height + gap
    return sheet


def side_by_side(images: list[Image.Image], gap: int = 0, bg=(255, 255, 255)) -> Image.Image:
    h = max(i.height for i in images)
    w = sum(i.width for i in images) + gap * (len(images) - 1)
    sheet = Image.new("RGB", (w, h), bg)
    x = 0
    for im in images:
        sheet.paste(im.convert("RGB"), (x, 0))
        x += im.width + gap
    return sheet


def save_jpg(image: Image.Image, name: str) -> None:
    image.convert("RGB").save(OUT / name, "JPEG", quality=88, optimize=True)
    print(OUT / name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. 대표 샘플: 카드 한 장
    body = "올해 입사하시고 벌써 한 해가 다 갔네요. 주말마다 산에 다니신다는 얘기 듣고 저도 등산화를 샀어요. 내년에는 같이 한번 올라가요."
    paras = letter(body, to="하늘 님께", sender="영업2팀 박서연 드림", date="2026. 11. 16.")
    w, h = page_pixels("a6", 150, landscape=True)
    card = render_page(paras, HandStyle(font="nanum-pen", size=36, seed=21), get_pen("gel"),
                       PageOptions(width=w, height=h, paper="plain", valign="center", dpi=150))
    save_jpg(card.image, "card.jpg")

    # 실제 획으로 쓴 카드 (획 자료: penbank.ATTRIBUTION, CC BY-SA 4.0)
    real = render_page(paras, HandStyle(font="real", size=40, seed=21), get_pen("gel"),
                       PageOptions(width=w, height=h, paper="plain", valign="center", dpi=150, proof=True))
    save_jpg(real.image, "real.jpg")

    # 스타일: 자주 쓰는 네 가지, 그리고 전체
    paras2 = letter("올해도 변함없이 믿고 함께해 주셔서 진심으로 감사드립니다. 보내 주신 마음 오래 기억하겠습니다. 새해에도 늘 건강하시길 바랍니다.",
                    to="김하늘 님께", sender="온새미 커피 대표 강민재 드림", date="2026. 12. 23.")
    options = PageOptions(width=w, height=h, paper="plain", valign="center", dpi=150, proof=True)
    items = []
    for key in ("basic", "neat", "tidy", "flow"):
        style, pen = apply_style(key, HandStyle(size=37, seed=5), get_pen("gel"))
        items.append((key, f"{STYLES[key].name} ({key})", render_page(paras2, style, pen, options)))
    save_jpg(contact_sheet(items, 2, 800), "styles.jpg")
    save_jpg(contact_sheet(render_versions(paras2, HandStyle(size=37, seed=5), get_pen("gel"), options), 2, 700), "versions.jpg")

    # 인쇄용 PDF (흰 바탕, 300dpi)
    w, h = page_pixels("a6", 300, landscape=True)
    printable = render_page(paras, HandStyle(font="nanum-pen", size=72, seed=21), get_pen("gel"),
                            PageOptions(width=w, height=h, paper="blank", valign="center"))
    print(save_pdf([printable], OUT / "card_print.pdf"))

    # 2. 흐트러짐: 0 은 폰트 그대로(모든 글자가 똑같음), 1 이 기본
    rows = []
    for m in (0.0, 1.0, 2.0, 3.0):
        page = render_page(f"가가가가가 를를를를를 요요요요요  (흐트러짐 {m:g})", HandStyle(font="nanum-pen", size=50, seed=4, messiness=m),
                           get_pen("gel"), PageOptions(width=1100, paper="blank", margin=(26, 30, 14, 30)))
        rows.append(page.image)
    stack(rows).save(OUT / "messiness.png", optimize=True)
    print(OUT / "messiness.png")

    # 2-1. 필체 버릇: 같은 폰트, 같은 문장인데 사람이 달라 보인다
    rows = []
    for habit in ("none", "big-cho", "small-vowel", "small-ieung", "big-ieung,small-jong", "narrow,slanted", "random"):
        page = render_page(f"안녕하세요, 올해도 정말 고마웠어요. ({habit})",
                           HandStyle(font="hi-melody", size=42, seed=3, habits=get_habits(habit, seed=11)),
                           get_pen("gel"), PageOptions(width=1100, paper="blank", margin=(22, 30, 12, 30)))
        rows.append(page.image)
    stack(rows).save(OUT / "habits.png", optimize=True)
    print(OUT / "habits.png")

    # 2-2. 줄 흔들림
    rows = []
    for w in (0.0, 1.0, 3.0):
        page = render_page(f"줄을 맞춰 쓰는 사람도 있고 조금씩 올라가는 사람도 있어요. (줄 흔들림 {w:g})",
                           HandStyle(font="nanum-pen", size=42, seed=6, wobble=w), get_pen("gel"),
                           PageOptions(width=1100, paper="blank", margin=(22, 30, 12, 30)))
        rows.append(page.image)
    stack(rows).save(OUT / "wobble.png", optimize=True)
    print(OUT / "wobble.png")

    # 3. 폰트
    rows = []
    for key, info in FONTS.items():
        page = render_page(f"따뜻한 말 한마디가 오래 남아요. ({key})", HandStyle(font=key, size=42, seed=8),
                           get_pen("gel"), PageOptions(width=1000, paper="blank", margin=(22, 30, 14, 30)))
        rows.append(page.image)
    stack(rows).save(OUT / "fonts.png", optimize=True)
    print(OUT / "fonts.png")

    # 4. 펜
    rows = []
    for key, pen in PENS.items():
        page = render_page(f"{pen.name}으로 쓴 글씨예요. 2026년 겨울 ({key})", HandStyle(font="nanum-pen", size=42, seed=5),
                           pen, PageOptions(width=1000, paper="plain", margin=(22, 30, 14, 30)))
        rows.append(page.image)
    save_jpg(stack(rows), "pens.jpg")

    # 5. 종이
    tiles = []
    for paper, pen, font in [("lined", "ballpoint-blue", "gaegu"), ("grid", "pencil", "hi-melody"),
                             ("kraft", "marker", "nanum-pen"), ("aged", "fountain", "nanum-pen")]:
        page = render_page(letter("늘 고맙습니다. 덕분에 한 해를 잘 보냈어요.", to="도윤 님께", sender="온새미 커피"),
                           HandStyle(font=font, size=34, seed=13), get_pen(pen),
                           PageOptions(width=560, height=400, paper=paper, valign="center"))
        tiles.append(page.image)
    save_jpg(stack([side_by_side(tiles[:2], 8), side_by_side(tiles[2:], 8)], 8), "papers.jpg")

    # 6. 게임 텍스처: 낡은 쪽지 / 투명 잉크를 다른 배경에 / 노멀맵
    note = "열쇠는 화분 밑에 뒀어.\n지하실 문은 절대 열지 마.\n- K"
    style = HandStyle(font="poor-story", size=40, seed=31, messiness=2.5, wobble=2.5)
    opts = dict(width=512, height=512, valign="center")
    aged = render_page(note, style, get_pen("fountain"), PageOptions(paper="aged", **opts))
    clear = render_page(note, style, get_pen("pencil", (235, 235, 225)), PageOptions(paper="transparent", **opts))
    wall = Image.new("RGB", (512, 512), (52, 70, 62))
    ImageDraw.Draw(wall).rectangle([0, 380, 512, 512], fill=(44, 60, 53))
    wall.paste(clear.image, mask=clear.image.getchannel("A"))
    save_jpg(side_by_side([aged.image, wall, normal_map(aged)], 8), "game_texture.jpg")


if __name__ == "__main__":
    main()
