"""자동 검수: 틀리게 읽힌 글자만 다른 표본으로 바꾸는지."""

from dataclasses import replace

import numpy as np
import pytest

from sonhangul import penbank, proof
from sonhangul.batch import CardText, check_card
from sonhangul.errors import SonError
from sonhangul.ink import get_pen
from sonhangul.page import PageOptions, render_page
from sonhangul.render import HandStyle, Paragraph, layout_text


def sample(k):
    """k 가 다르면 폭이 다른 네모난 글자."""
    w = 0.6 + 0.02 * k
    return {"strokes": [np.array([[0, -0.5, 1], [w, -0.5, 1], [w, 0.5, 1]], float), np.array([[0, -0.5, 1], [0, 0.5, 1]], float)],
            "split": None}


@pytest.fixture
def bank(monkeypatch):
    glyphs = {c: [sample(k) for k in range(8)] for c in "가나다라마"}
    monkeypatch.setattr(penbank, "_BANK", {"glyphs": glyphs, "weak": {"마"}, "version": penbank.BANK_VERSION})
    return glyphs


def width_of(g):
    return round(float(np.ptp(np.concatenate(g.contours)[:, 0])), 3)


def lay(text, **kw):
    return layout_text([Paragraph(text)], HandStyle(font="real", seed=1, wobble=0, **kw), width=900)


def fake_judge(bad):
    """bad(글자, 폭) 이 참인 글자를 잘못 읽는 판독기."""
    return lambda glyphs, chunk, size, nib: ([i for i in chunk if bad(glyphs[i].ch, width_of(glyphs[i]))], [])


def test_misread_aligns_missing_and_extra_letters():
    assert proof.misread("커피드림", "커퍼드림") == [1]
    assert proof.misread("커피드림", "커드림") == [1]
    assert proof.misread("커피드림", "커피!드 림.") == []
    assert proof.misread("영업2팀", "영업1팀") == [2]
    assert proof.misread("영업A팀", "영업B팀") == [], "영문은 바꿀 표본이 없어 보지 않는다"


def test_swap_changes_only_that_letter(bank):
    before, after = lay("가나다 가나다"), lay("가나다 가나다", swaps={1: 1})
    a, b = [width_of(g) for g in before.glyphs], [width_of(g) for g in after.glyphs]
    assert a[1] != b[1]
    assert a[:1] + a[2:] == b[:1] + b[2:]
    assert [g.space for g in before.glyphs] == [False, False, False, True, False, False]


def test_proofread_replaces_misread_letters(bank, monkeypatch):
    first = [width_of(g) for g in lay("가나다 라가나").glyphs]
    monkeypatch.setattr(proof, "_judge", fake_judge(lambda ch, w: w == first[1] and ch == "나"))
    out = proof.proofread(lambda swaps: lay("가나다 라가나", swaps=swaps), 56, 0.05)
    assert out.fixed >= 1 and out.doubts == [] and out.proofed
    assert width_of(out.glyphs[1]) != first[1]
    assert width_of(out.glyphs[0]) == first[0]


def test_proofread_reports_what_it_cannot_fix(bank, monkeypatch):
    monkeypatch.setattr(proof, "_judge", fake_judge(lambda ch, w: ch == "라"))
    out = proof.proofread(lambda swaps: lay("가나 다라마", swaps=swaps), 56, 0.05)
    assert out.doubts == [("라", "다라마")] and out.fixed == 0
    assert out.uncertain == set(), "제대로 읽힌 '마' 는 더 알리지 않는다"


def test_page_is_still_written_when_the_reader_is_missing(bank, monkeypatch):
    def broken(*args):
        raise SonError("내려받지 못함")

    monkeypatch.setattr(proof, "read", broken)
    options = PageOptions(width=400, paper="blank", proof=True)
    page = render_page("가나다", HandStyle(font="real", seed=1), get_pen("gel"), options)
    assert not page.layout.proofed and page.alpha.max() > 0.5
    card = CardText(1, "하늘", "", "가나다", "")
    assert any("검수를 하지 못함" in issue for issue in check_card(card, page, True))
    assert not check_card(card, replace(page, layout=replace(page.layout, proofed=True, uncertain=set())), True)


def test_failed_download_is_not_repeated(monkeypatch):
    calls = []

    def fail():
        calls.append(1)
        raise SonError("끊김")

    monkeypatch.setattr(proof, "_load", fail)
    monkeypatch.setattr(proof, "_failed", None)
    for _ in range(3):
        with pytest.raises(SonError):
            proof._reader()
    assert len(calls) == 1


def test_real_reader_reads_a_plain_font(monkeypatch):
    monkeypatch.setattr(proof, "_failed", None)
    try:
        proof._load()
        glyphs = layout_text([Paragraph("고맙습니다")], HandStyle(font="gaegu", messiness=0, wobble=0, seed=0), width=900).glyphs
    except SonError as exc:
        pytest.skip(str(exc).splitlines()[0])
    assert proof._check(glyphs, list(range(5)), 56.0, 0.05) == []
