"""내 글씨: 쓰기 종이에 폰트로 글자를 써 넣어 사진처럼 만든 뒤, 읽고 쓰는 것까지 본다."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from sonhangul import cli, myhand
from sonhangul.errors import SonError
from sonhangul.fonts import ensure_font
from sonhangul.ink import get_pen
from sonhangul.jamo import decompose
from sonhangul.page import PageOptions, render_page
from sonhangul.render import HandStyle

DPI = 150
SKIP, WRONG = 3, 5  # 비워 두는 칸, 다른 글자를 쓰는 칸


@pytest.fixture(scope="session")
def photo(tmp_path_factory):
    """첫 장을 다 쓰고 비스듬히, 거꾸로 찍은 사진."""
    try:
        font = ImageFont.truetype(str(ensure_font("gaegu")), int(8.5 / 25.4 * DPI * 1.25))
        page = myhand.draw_sheet(0).convert("RGB")
    except SonError as exc:
        pytest.skip(str(exc))
    k = page.width / myhand.PAPER[0]
    d = ImageDraw.Draw(page)
    for i, ch in enumerate(myhand.SHEETS[0]):
        x, y = myhand.cell_box(i)
        if i != SKIP:
            d.text(((x + myhand.BOX / 2) * k, (y + myhand.BOX / 2) * k), "형" if i == WRONG else ch, font=font, fill=(35, 35, 45), anchor="mm")
    desk = Image.new("RGB", (int(page.width * 1.15), int(page.height * 1.12)), (120, 100, 85))
    desk.paste(page, (int(page.width * 0.07), int(page.height * 0.05)))
    shot = desk.rotate(182, expand=True, fillcolor=(120, 100, 85), resample=Image.BICUBIC).resize((1700, 2340), Image.LANCZOS)
    shade = np.linspace(0.75, 1.0, shot.width)[None, :, None]
    shot = Image.fromarray((np.asarray(shot) * shade).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    path = tmp_path_factory.mktemp("photo") / "sheet.jpg"
    shot.save(path, quality=88)
    return path


@pytest.fixture(scope="session")
def home(tmp_path_factory):
    return tmp_path_factory.mktemp("hands")


@pytest.fixture(autouse=True)
def private_home(home, monkeypatch):
    monkeypatch.setattr(myhand, "hands_dir", lambda: home)


@pytest.fixture(scope="session")
def learned(photo, home):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(myhand, "hands_dir", lambda: home)
        return myhand.add_photos("시험", [photo], consent=True)


def test_sheets_have_no_repeats_and_fit():
    letters = "".join(myhand.SHEETS)
    assert all(len(s) == 120 for s in myhand.SHEETS) and len(set(letters)) == len(letters)
    assert set("0123456789.,!?~") <= set(myhand.SHEETS[1])


def test_reads_a_tilted_upside_down_photo(learned):
    path, (report,) = learned
    assert path.exists() and report.sheet == 0
    assert report.empty == [myhand.SHEETS[0][SKIP]]
    assert len(report.read) >= 90


def test_wrong_letter_is_not_learned(learned):
    _, (report,) = learned
    ch = myhand.SHEETS[0][WRONG]
    assert ch in dict(report.misread) and ch not in report.read
    assert ch not in myhand.load_hand("시험")["glyphs"].written


def test_unwritten_letters_are_built_from_the_same_writer(learned):
    glyphs = myhand.load_hand("시험")["glyphs"]
    for ch in "강봄짧봐의":
        assert ch in glyphs.written or glyphs.get(ch), ch
        assert all(len(s["strokes"]) for s in glyphs.get(ch))


def test_same_seed_same_card(learned):
    def card():
        return np.asarray(render_page("고맙습니다! 3시에 봬요.", HandStyle(font="my:시험", size=60, seed=4), get_pen("gel"),
                                      PageOptions(width=900, paper="blank")).image)

    assert np.array_equal(card(), card())


def test_consent_is_required(photo, home):
    with pytest.raises(SonError, match="허락"):
        myhand.add_photos("몰래", [photo], consent=False)
    assert not (home / "몰래.json").exists()


def test_cli_asks_consent_when_not_interactive(photo, monkeypatch):
    monkeypatch.setattr("sys.stdin", open("/dev/null"))
    assert cli.main(["hand", "add", "몰래", str(photo)]) != 0
    assert "몰래" not in myhand.list_hands()


@pytest.mark.parametrize("name", ["../밖", "a/b", "", ".숨김", "x" * 31])
def test_bad_names_are_refused(name):
    with pytest.raises(SonError):
        myhand.hand_path(name)


def test_picture_without_a_sheet_is_refused(tmp_path):
    Image.new("RGB", (1500, 2000), (240, 240, 240)).save(tmp_path / "blank.png")
    with pytest.raises(SonError, match="귀퉁이"):
        myhand.read_photo(tmp_path / "blank.png")


def test_drop_and_delete(learned, home):
    copy = home / "사본.json"
    copy.write_bytes(learned[0].read_bytes())
    ch = next(c for c in learned[1][0].read if decompose(c))
    assert myhand.drop_letters("사본", ch) == [ch]
    assert ch not in myhand.load_hand("사본")["glyphs"].written
    myhand.check_image("사본").save(myhand.check_path("사본"))
    myhand.delete_hand("사본")
    assert not copy.exists() and not myhand.check_path("사본").exists() and "사본" not in myhand.list_hands()


def test_hands_are_never_committed():
    root = Path(__file__).parents[1]
    if not (root / ".git").exists():
        pytest.skip("git 저장소가 아니다")
    for name in ("hands/누구.json", "hands/누구_확인.png", "쓰기종이.pdf"):
        assert subprocess.run(["git", "check-ignore", "-q", name], cwd=root).returncode == 0, name
