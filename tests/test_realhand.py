"""실제 획으로 쓰는 글씨. 내려받지 않고 손으로 만든 작은 은행으로 시험한다."""

import numpy as np
import pytest

from sonhangul import cli, penbank
from sonhangul.batch import sign
from sonhangul.ink import get_pen
from sonhangul.page import PageOptions, letter, render_page
from sonhangul.realhand import RealHand, compose_glyph, digit_samples, lean, smooth, soften, straighten
from sonhangul.render import HandStyle, Paragraph, layout_text
from sonhangul.strokesplit import _C0, _J0, _T0, _complete, _drop_period, align, split_jamo

COUNTS = [np.array(_C0, float), np.array(_J0, float), np.array(_T0, float)]


def _line(*pts):
    p = np.array(pts, float)
    t = np.linspace(0, 1, 12)
    s = np.linspace(0, 1, len(p))
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1]), np.ones(12)]


# 자모 획 (글자 높이 1, y 는 아래가 +)
KIYEOK = [_line((0, -.35), (.3, -.38), (.05, .2))]
NIEUN = [_line((0, -.35), (.02, .1), (.3, .05))]
A = [_line((.45, -.5), (.44, .5)), _line((.45, -.05), (.62, -.08))]
I = [_line((.45, -.5), (.44, .5))]
BOX = [_line((.1, .1), (.12, .4)), _line((.1, .1), (.42, .08), (.4, .4)), _line((.1, .42), (.42, .4))]
GA, NA, GI, NI = KIYEOK + A, NIEUN + A, KIYEOK + I, NIEUN + I


@pytest.fixture
def bank(monkeypatch):
    def samples(ch, strokes, n=6):
        out = []
        for k in range(n):
            scaled = [s * (1 + 0.02 * k, 1 + 0.03 * k, 1) for s in strokes]
            out.append({"strokes": scaled, "split": split_jamo(ch, scaled, COUNTS)})
        return out

    glyphs = {"가": samples("가", GA), "나": samples("나", NA), "기": samples("기", GI)}
    monkeypatch.setattr(penbank, "_BANK", {"version": 1, "glyphs": glyphs})
    return glyphs


def test_align_gives_each_syllable_its_own_strokes():
    strokes, x = [], 0.0
    for g in (GA, NI, NA):
        strokes += [s + (x, 0, 0) for s in g]
        x += 0.8
    cost, segs = align("가니나", strokes, COUNTS)
    assert segs == [("가", 0, 3), ("니", 3, 5), ("나", 5, 8)]


def test_sample_that_lost_its_side_branch_is_rejected():
    """'가' 의 곁줄기가 다음 글자로 넘어가면 '기' 로 읽힌다. 그런 표본은 쓰지 않는다."""
    assert _complete("가", GA)
    assert not _complete("가", GI)
    assert _complete("기", GI) and not _complete("기", GA)
    dot = _line((.6, .3), (.61, .31))
    assert not _complete("가", GI + [dot]), "마침표 점을 곁줄기로 착각하면 안 된다"


def test_sample_with_neighbours_branch_on_its_left_is_rejected():
    stray = _line((-.2, 0), (-.05, 0))
    assert not _complete("기", [stray] + GI)


def test_period_is_removed_but_side_branch_is_kept():
    dot = _line((.7, .45), (.71, .46))
    assert len(_drop_period(GA + [dot], 1.0)) == 3
    assert len(_drop_period(GA, 1.0)) == 3


def test_split_jamo():
    assert split_jamo("가", GA, COUNTS) == (1, 3)
    assert split_jamo("기", GI, COUNTS) == (1, 2)


def test_vowel_stem_is_never_counted_as_the_initial():
    """세로획이 첫소리로 묶이면 ㅁ 을 바꿔 끼울 때 모음이 사라져 '맙' 이 '믑' 이 된다."""
    counts = [c.copy() for c in COUNTS]
    counts[0][6] = 4.0  # ㅁ 을 네 획으로 잘못 배웠더라도
    assert split_jamo("마", BOX + A, counts) == (3, 5)


def test_missing_syllable_is_built_from_real_parts(bank):
    made = compose_glyph("니", bank)  # 은행에 없음: 나의 ㄴ + 기의 ㅣ
    assert made is not None and len(made["strokes"]) == 2
    assert compose_glyph("한", bank) is None, "짜임이 같은 글자가 없으면 만들지 않는다"


def test_repeated_letter_uses_different_samples(bank):
    hand = RealHand(np.random.default_rng(1), 1.0)
    picks = [id(hand.pick("가")) for _ in range(8)]
    assert all(a != b for a, b in zip(picks, picks[1:])), "바로 앞과 같은 표본을 쓰지 않는다"
    assert len(set(picks)) >= 4
    calm = RealHand(np.random.default_rng(1), 0.0)
    assert calm.pick("가") is calm.pick("가")


def test_real_layout_is_reproducible_and_inside_the_page(bank):
    style = HandStyle(font="real", size=40, seed=3)
    kw = dict(width=420, margin=(30, 30, 30, 30))
    a = layout_text([Paragraph("가나 기가 나기 " * 6)], style, **kw)
    b = layout_text([Paragraph("가나 기가 나기 " * 6)], style, **kw)
    assert len(a.baselines) > 1
    pa, pb = (np.concatenate([s for g in x.glyphs for s in g.strokes]) for x in (a, b))
    assert np.array_equal(pa, pb)
    assert pa[:, 0].min() > 0 and pa[:, 0].max() < 420


def test_neighbours_do_not_overlap_and_spaces_are_wider(bank):
    layout = layout_text([Paragraph("기기 기")], HandStyle(font="real", size=100, seed=1, wobble=0), width=900)
    box = [(np.concatenate(g.strokes)[:, 0].min(), np.concatenate(g.strokes)[:, 0].max()) for g in layout.glyphs]
    near, far = box[1][0] - box[0][1], box[2][0] - box[1][1]
    assert -0.2 * 86 < near < 0.25 * 86
    assert far > near + 15


def test_flow_prefers_joined_strokes(bank):
    joined = {"strokes": [np.concatenate(GA)], "split": None}
    bank["가"] = bank["가"][:4] + [joined] * 4
    hand = RealHand(np.random.default_rng(1), 0.6, flow=0.8)
    assert all(len(hand.pick("가")["strokes"]) == 1 for _ in range(10))


def test_tidy_levels_tilted_strokes():
    tilted = [np.array([[0, 0.2, 1], [1, 0, 1]], float), np.array([[0.5, 0.2, 1], [0.6, 1.2, 1]], float)]
    before, after = lean(tilted), lean(straighten(tilted, 0.75))
    assert abs(after[0]) < 0.5 * abs(before[0]) and abs(after[1]) < 0.5 * abs(before[1])


def test_soften_keeps_both_ends():
    s = np.array([[0, 0, 1], [0.5, 0, 1], [0.5, 0.5, 1], [1, 0.5, 1]], float)
    q = soften(s, 0.8)
    assert np.allclose(q[0], s[0]) and np.allclose(q[-1], s[-1])
    assert np.hypot(*(q[:, :2] - [0.5, 0]).T).min() > 0.005, "모서리는 둥글어진다"


def test_digits_and_marks_are_drawn(bank):
    layout = layout_text([Paragraph("2026. 12. 23. (가) 50%")], HandStyle(font="real", size=40, seed=1), width=1200)
    assert not layout.missing
    assert len(layout.glyphs) == len("2026.12.23.(가)50%")


def test_real_page_renders_with_every_ruled_paper(bank):
    for paper in ("blank", "lined"):
        page = render_page(
            letter("가나 기가", to="나나 가", sender="기나", date="12. 23."),
            HandStyle(font="real", size=40, seed=1), get_pen("ballpoint"),
            PageOptions(width=600, height=500, paper=paper),
        )
        assert page.image.size == (600, 500) and page.alpha.max() > 0.5


def test_habits_apply_to_real_strokes(bank):
    from sonhangul.habits import get_habits

    def cho_height(habit):
        style = HandStyle(font="real", size=100, seed=1, messiness=0, wobble=0, habits=get_habits(habit))
        g = layout_text([Paragraph("가")], style, width=400).glyphs[0]
        return np.ptp(g.strokes[0][:, 1]) / np.ptp(np.concatenate(g.strokes)[:, 1])

    assert cho_height("big-cho") > cho_height("none") * 1.1


def test_smooth_passes_through_the_recorded_points():
    s = np.array([[0, 0, 1], [1, 1, 1], [2, 0, 1]], float)
    dense = smooth(s, 0.05)
    assert len(dense) > 30
    for p in s:
        assert np.hypot(*(dense[:, :2] - p[:2]).T).min() < 1e-9


def test_signature_closing():
    assert sign("박서연", "드림") == "박서연 드림"
    assert sign("박서연 올림", "드림") == "박서연 올림"
    assert sign("박서연", "") == "박서연"
    assert sign("  ", "드림") is None


def test_cli_uses_real_handwriting_by_default(bank, tmp_path, capsys):
    out = tmp_path / "r.png"
    assert HandStyle().font == "real"
    assert cli.main(["render", "가나 기", "--seed", "1", "--width", "500", "-o", str(out)]) == 0
    assert out.is_file()
    assert "Jo YW" in capsys.readouterr().err, "출처 표시가 필요한 글씨체임을 알린다"


def test_neat_style_is_even_but_not_stamped(bank):
    """단정하게: 줄은 곧고 크기는 고르되, 같은 글자의 모양은 계속 달라야 한다."""
    from sonhangul.versions import apply_style

    style, _ = apply_style("neat", HandStyle(size=100, seed=2), get_pen("gel"))
    assert (style.messiness, style.wobble) == (0.3, 0.0)
    layout = layout_text([Paragraph("가" * 12)], style, width=3000)
    boxes = [np.concatenate(g.strokes) for g in layout.glyphs]
    mids = [(p[:, 1].min() + p[:, 1].max()) / 2 for p in boxes]
    assert np.ptp(mids) < 1.0, "글자 가운데가 한 줄에 놓인다"
    assert np.ptp([np.ptp(p[:, 1]) for p in boxes]) < 6, "크기가 고르다"
    hand = RealHand(np.random.default_rng(1), style.messiness)
    assert len({id(hand.pick("가")) for _ in range(40)}) >= 5
    assert (HandStyle().messiness, HandStyle().wobble) == (1.0, 1.0), "기본은 조금씩 다른 자연스러운 글씨"


def test_cli_style_and_explicit_values(bank, font):
    def built(*extra):
        args = cli.build_parser().parse_args(["render", "가", *extra])
        style, pen, _ = cli._style_and_options(args, for_pdf=False)
        return style, pen

    assert (built()[0].messiness, built()[0].wobble) == (1.0, 1.0)
    neat = built("--style", "neat")[0]
    assert (neat.messiness, neat.wobble) == (0.3, 0.0)
    mixed = built("--style", "neat", "--wobble", "2")[0]
    assert (mixed.messiness, mixed.wobble) == (0.3, 2.0), "직접 준 값이 우선한다"
    flowing, flowing_pen = built("--style", "flow")
    assert flowing.flow > 0 and flowing.wobble < 0.5, "흘려 써도 줄은 곧다"
    assert flowing_pen.flex > 0.5, "힘을 주고 뺀 자국"
    assert built("--style", "neat", "--font", font)[0].font == font
    assert built("--style", "fountain")[1].key == "fountain"
    assert built("--style", "fountain", "--pen", "pencil")[1].key == "pencil"
    assert built("--style", "big-cho")[0].habits.cho > 1
    assert built("--style", "big-cho", "--cho", "0.8")[0].habits.cho == 0.8


def test_download_failure_points_to_font_styles(tmp_path, monkeypatch):
    import urllib.error

    def refuse(*args, **kw):
        raise urllib.error.URLError("막힘")

    monkeypatch.setattr(penbank.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(penbank.time, "sleep", lambda s: None)
    with pytest.raises(penbank.SonError, match="--font nanum-pen"):
        penbank.download(tmp_path / "x.parquet")


def test_choice_list_covers_everyday_letters():
    """자주 쓰는 2,350자는 모두 고른 표본이 있고, 확인하지 못한 글자는 따로 표시돼 있다."""
    import json

    listed = json.loads(penbank.CHOICES.read_text(encoding="utf-8"))
    everyday = [bytes([a, b]).decode("euc-kr") for a in range(0xB0, 0xC9) for b in range(0xA1, 0xFF)]
    covered = [ch for ch in everyday if ch in listed["glyphs"]]
    assert len(covered) >= 2250
    assert not set(listed["glyphs"]) & set(listed["weak"])
    text = "안녕하세요늘고맙습니다올해도건강하시길바랍니다감사드려요좋은하루보내세요영업팀드림님께김이박최정강조윤장임"
    assert all(len(listed["glyphs"][ch]) >= 4 for ch in text)
    assert "Jo YW" in listed["about"]


def test_assemble_scales_and_joins_pieces():
    line = [np.array([[10, 2, 300], [11, 4, 500]], float), np.array([[12, 2, 400], [12, 6, 400]], float)]
    out = penbank.assemble([[1, 2], [7, 0, 1, 0.5, 0.5, -5, -2], [7, 1, 2, 1, 1, 0, 0]], {7: line})
    assert out["split"] == (1, 2) and len(out["strokes"]) == 2
    assert np.allclose(out["strokes"][0][:, :2], [[0, -1], [0.5, 0]])
    assert np.allclose(out["strokes"][0][:, 2], [0.75, 1.25]), "필압은 그 부분의 중앙값을 1 로"


def test_unverified_letters_are_flagged(bank):
    layout = layout_text([Paragraph("가니")], HandStyle(font="real", size=40, seed=1), width=400)
    assert layout.uncertain == {"니"}, "표본이 없어 조합한 글자"
    assert len(layout.glyphs) == 2


def test_built_bank_samples_are_whole():
    if not penbank.bank_path().is_file():
        pytest.skip("글자 은행 없음")
    glyphs = penbank.load_bank()["glyphs"]
    for ch in "하가나다마사자라바화맙맞많말김팀님림":
        for s in glyphs[ch]:
            assert _complete(ch, s["strokes"]), ch


def test_cli_versions(bank, font, tmp_path):
    from sonhangul.versions import STYLES

    out = tmp_path / "v.png"
    assert cli.main(["render", "가나 기가", "--versions", "--seed", "1", "--width", "400", "-o", str(out)]) == 0
    assert (tmp_path / "v_all.png").is_file()
    assert len(list(tmp_path.glob("v_[0-9]*_*.png"))) == len(STYLES)


def test_digits_are_real_and_vary(bank):
    samples = digit_samples()
    assert sorted(samples) == list("0123456789") and min(map(len, samples.values())) >= 8
    for ch, group in samples.items():
        for s in group:
            pts = np.concatenate(s["strokes"])
            assert np.isfinite(pts).all() and 0.6 < np.ptp(pts[:, 1]) < 0.7
            assert len(s["strokes"]) == (2 if ch in "45" else 1), "가로줄 그은 7 이나 밑줄 그은 1 은 쓰지 않는다"
    style = HandStyle(font="real", size=60, seed=4)
    glyphs = layout_text([Paragraph("2222")], style, width=900).glyphs
    shapes = [np.concatenate(g.strokes)[:, :2] for g in glyphs]
    assert len({(len(s), round(float(np.ptp(s[:, 0])), 2)) for s in shapes}) == 4
    again = layout_text([Paragraph("2222")], style, width=900).glyphs
    assert all(np.array_equal(np.concatenate(a.strokes), np.concatenate(b.strokes)) for a, b in zip(glyphs, again))
