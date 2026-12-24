"""브라우저 미리보기(Gradio). `handwrite web` 으로 띄운다."""

from __future__ import annotations

import os
import tempfile
from dataclasses import replace
from pathlib import Path

from .compose import Recipient, compose
from .config import Settings, load_env
from .errors import SonError
from .export import save_pdf, save_png
from . import myhand
from .fonts import DEFAULT_FONT, FONTS, MY_PREFIX, REAL_FONT, REAL_NAME
from .habits import PRESETS, Habits, get_habits
from .ink import DEFAULT_PEN, PENS, get_pen
from .page import PAGE_SIZES_MM, PageOptions, letter, mm_to_px, page_pixels, render_page
from .paper import DEFAULT_PAPER, PAPERS
from .proof import describe_doubts
from .render import HandStyle
from .versions import STYLES, apply_style

FREE_SIZE = "자유(글 길이에 맞춤)"


def make_page(text, to, sender, font, pen, paper, page_name, size_mm, messiness, seed,
              habit=None, wobble=1.0, look="basic", dpi=200):
    """화면에서 고른 값으로 한 장을 그린다. UI 없이도 부를 수 있게 따로 둔다."""
    text = (text or "").strip()
    if not text:
        raise SonError("쓸 글을 입력하세요.")
    size = float(mm_to_px(float(size_mm), dpi))
    if page_name and page_name != FREE_SIZE:
        width, height = page_pixels(page_name, dpi)
        valign = "top" if page_name in ("a4", "a5") else "center"
    else:
        width, height, valign = mm_to_px(150, dpi), None, "top"
    habits = get_habits(",".join(habit) if habit else "none", int(seed))
    style, styled_pen = apply_style(look or "basic", HandStyle(size=size, seed=int(seed)), get_pen(pen))
    style = replace(style, font=font, messiness=float(messiness), wobble=float(wobble),
                    habits=style.habits if habits == Habits() else habits)
    options = PageOptions(width=width, height=height, paper=paper, valign=valign, dpi=dpi, proof=True)
    content = letter(text, to=(to or "").strip() or None, sender=(sender or "").strip() or None)
    return render_page(content, style, styled_pen if pen == DEFAULT_PEN else get_pen(pen), options)


def suggest(name, relation, traits, request, tone, length, sender):
    """문구 후보 세 개를 만든다. 키가 없으면 미리 적어 둔 문구가 나온다."""
    if not (name or "").strip():
        raise SonError("받는 사람 이름을 입력하세요.")
    recipient = Recipient(
        name=name.strip(), relation=relation or "",
        traits=[t.strip() for t in (traits or "").split(",") if t.strip()],
        request=request or "", tone=tone or "따뜻하고 담백하게", length=length, sender=sender or "",
    )
    return compose(recipient, Settings.from_env(), variants=3)


def font_choices() -> list[tuple[str, str]]:
    mine = [(f"{name} (내 글씨)", MY_PREFIX + name) for name in myhand.list_hands()]
    return [(REAL_NAME, REAL_FONT), *mine, *[(i.name, k) for k, i in FONTS.items()]]


def learn_hand(name, photos, consent, keep=""):
    """쓰기 종이 사진으로 글씨를 만들거나 보탠다. (글꼴 이름, 확인 그림, 알림)"""
    if not consent:
        raise SonError("글씨 주인의 허락을 확인하는 칸에 체크해 주세요.")
    if not photos:
        raise SonError("쓰기 종이를 찍은 사진을 올려 주세요.")
    path, reports = myhand.add_photos((name or "").strip(), photos, consent=bool(consent), keep=(keep or "").strip())
    note = "\n".join(f"사진 {n}: {r.describe()}" for n, r in enumerate(reports, 1))
    return MY_PREFIX + path.stem, myhand.check_image(path.stem), note


def build():
    import gradio as gr

    def on_sheet():
        return str(myhand.save_sheets(Path(tempfile.mkdtemp(prefix="sonhangul_")) / "쓰기종이.pdf"))

    def on_learn(*values):
        try:
            key, picture, note = learn_hand(*values)
        except SonError as exc:
            raise gr.Error(str(exc)) from exc
        return gr.update(choices=font_choices(), value=key), picture, note

    def on_drop(name, letters):
        try:
            gone = myhand.drop_letters((name or "").strip(), letters or "")
            return myhand.check_image(name.strip()), "지운 글자: " + (" ".join(gone) or "없음")
        except SonError as exc:
            raise gr.Error(str(exc)) from exc

    def on_delete(name):
        try:
            myhand.delete_hand((name or "").strip())
        except SonError as exc:
            raise gr.Error(str(exc)) from exc
        return gr.update(choices=font_choices(), value=DEFAULT_FONT), None, f"'{name.strip()}' 글씨를 지웠습니다."

    def on_render(*values):
        try:
            page = make_page(*values)
        except SonError as exc:
            raise gr.Error(str(exc)) from exc
        tmp = Path(tempfile.mkdtemp(prefix="sonhangul_"))
        png = save_png(page, tmp / "handwriting.png")
        pdf = save_pdf([page], tmp / "handwriting.pdf")
        note = []
        if page.shrunk:
            note.append(f"글이 넘쳐서 글씨를 줄였습니다({page.size / page.dpi * 25.4:.1f}mm).")
        if page.layout.overflow:
            note.append("글이 종이에 다 들어가지 않았습니다.")
        if page.layout.doubts:
            note.append("확인해 보세요. 기계가 잘못 읽은 글자: " + describe_doubts(page.layout.doubts))
        if page.layout.uncertain:
            note.append("알아보기 어려울 수 있는 글자: " + " ".join(sorted(page.layout.uncertain)))
        if page.layout.missing:
            note.append("폰트에 없는 글자: " + " ".join(sorted(page.layout.missing)))
        return page.image, [str(png), str(pdf)], " ".join(note)

    def on_suggest(*values):
        try:
            messages = suggest(*values)
        except SonError as exc:
            raise gr.Error(str(exc)) from exc
        label = "AI가 쓴 문구" if messages[0].source == "llm" else "미리 적어 둔 문구(API 키 없음: 받는 사람 특징이 들어가지 않습니다)"
        return gr.update(choices=[m.text for m in messages], value=messages[0].text, label=label), messages[0].text

    with gr.Blocks(title="son-hangul 손글씨", analytics_enabled=False, delete_cache=(3600, 3600)) as demo:
        gr.Markdown("# son-hangul\n글을 넣으면 사람이 쓴 것 같은 손글씨로 그려 줍니다.")
        with gr.Row():
            with gr.Column(scale=1):
                with gr.Accordion("받는 사람에 맞춘 문구 만들기", open=False):
                    name = gr.Textbox(label="받는 사람 이름")
                    relation = gr.Textbox(label="관계", placeholder="고객, 직원, 동료 ...")
                    traits = gr.Textbox(label="특징(쉼표로 구분)", placeholder="올해 입사, 등산 좋아함")
                    request = gr.Textbox(label="요청사항", placeholder="한 해 수고했다는 말")
                    tone = gr.Textbox(label="어조", value="따뜻하고 담백하게")
                    length = gr.Radio([("한 줄", "1"), ("두 줄", "2"), ("짧은 편지", "letter")], value="2", label="길이")
                    suggest_btn = gr.Button("문구 만들기")
                    picks = gr.Radio([], label="문구 후보")
                with gr.Accordion("내 글씨 넣기", open=False):
                    gr.Markdown("1. 쓰기 종이를 받아 실제 크기(100%)로 인쇄합니다.\n2. 검은 펜으로 칸마다 쓰고, 네 귀퉁이가 다 나오게 찍습니다.\n"
                                "3. 사진을 올립니다. 글씨와 사진은 이 컴퓨터 밖으로 보내지 않습니다.")
                    sheet_btn = gr.Button("쓰기 종이 만들기")
                    sheet_file = gr.File(label="쓰기 종이(PDF)", interactive=False)
                    hand_name = gr.Textbox(label="글씨 이름", placeholder="대표님")
                    photos = gr.Files(label="사진(JPG, PNG)", file_types=["image"], type="filepath")
                    keep = gr.Textbox(label="그대로 배울 글자(선택)", placeholder="기계가 잘못 읽어 뺀 글자 가운데 제대로 쓴 것")
                    consent = gr.Checkbox(label=myhand.CONSENT, value=False)
                    learn_btn = gr.Button("내 글씨 만들기", variant="primary")
                    learn_note = gr.Textbox(label="읽은 결과", lines=6, interactive=False)
                    letters = gr.Textbox(label="잘못 배운 글자 지우기", placeholder="뵈꼼")
                    with gr.Row():
                        drop_btn = gr.Button("이 글자들 지우기")
                        delete_btn = gr.Button("글씨 통째로 지우기", variant="stop")
                    check = gr.Image(label="확인 그림: 작은 글자와 다르게 쓴 칸이 없는지 봐 주세요", type="pil", interactive=False)
                text = gr.Textbox(label="쓸 글", lines=5, value="오늘도 수고 많으셨어요.\n내일 봬요!")
                to = gr.Textbox(label="받는 사람 줄(선택)", placeholder="민수 님께")
                sender = gr.Textbox(label="보내는 사람 줄(선택)", placeholder="서연 드림")
                font = gr.Dropdown(font_choices(), value=DEFAULT_FONT, label="글씨체")
                pen = gr.Dropdown([(p.name, k) for k, p in PENS.items()], value=DEFAULT_PEN, label="펜")
                paper = gr.Dropdown([(p.name, k) for k, p in PAPERS.items()], value=DEFAULT_PAPER, label="종이")
                page_name = gr.Dropdown([FREE_SIZE, *PAGE_SIZES_MM], value="a6", label="용지")
                size_mm = gr.Slider(3, 12, value=6.5, step=0.5, label="글씨 크기(mm)")
                look = gr.Radio([(STYLES[k].name, k) for k in ("basic", "neat", "tidy", "flow", "casual")], value="basic",
                                label="스타일(고르면 흐트러짐과 줄 흔들림이 알맞게 바뀝니다)")
                habit = gr.Dropdown(
                    [("어떤 한 사람(시드로 정함)", "random"), *[(name, key) for key, (name, _) in PRESETS.items() if key != "none"]],
                    value=[], multiselect=True, label="필체 버릇(여러 개 겹칠 수 있음)",
                )
                messiness = gr.Slider(0, 3, value=1.0, step=0.1, label="흐트러짐(0 = 폰트 그대로, 1 = 또박또박, 3 = 급하게)")
                wobble = gr.Slider(0, 3, value=1.0, step=0.1, label="줄 흔들림(0 = 곧게)")
                seed = gr.Number(value=1, precision=0, label="시드(바꾸면 다시 쓴 것처럼 달라짐)")
                render_btn = gr.Button("손글씨로 쓰기", variant="primary")
            with gr.Column(scale=2):
                image = gr.Image(label="미리보기", type="pil")
                files = gr.Files(label="내려받기(PNG, PDF)")
                note = gr.Markdown()

        inputs = [text, to, sender, font, pen, paper, page_name, size_mm, messiness, seed, habit, wobble, look]
        sheet_btn.click(on_sheet, None, sheet_file)
        learn_btn.click(on_learn, [hand_name, photos, consent, keep], [font, check, learn_note])
        drop_btn.click(on_drop, [hand_name, letters], [check, learn_note])
        delete_btn.click(on_delete, hand_name, [font, check, learn_note])
        render_btn.click(on_render, inputs, [image, files, note])
        look.change(
            lambda k: tuple(1.0 if v is None else v for v in (STYLES[k].messiness, STYLES[k].wobble)),
            look, [messiness, wobble],
        )
        suggest_btn.click(on_suggest, [name, relation, traits, request, tone, length, sender], [picks, text])
        picks.change(lambda v: v or gr.skip(), picks, text)
    return demo


def launch(host: str = "127.0.0.1", port: int = 7860) -> None:
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # 글씨와 명단을 다루므로 밖으로 아무 통계도 보내지 않는다
    try:
        import gradio  # noqa: F401
    except ImportError as exc:
        raise SonError("웹 화면에는 Gradio 가 필요합니다: pip install 'son-hangul[web]'") from exc
    load_env()
    build().launch(server_name=host, server_port=port)
