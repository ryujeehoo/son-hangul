"""명단 일괄 처리: recipients.csv → messages.csv(검토·수정) → 카드 이미지/PDF.

문장 생성과 렌더링을 나눠 둔다. messages.csv 를 사람이 고친 뒤 렌더링만 다시 돌릴 수 있다.
"""

from __future__ import annotations

import csv
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .compose import Message, Recipient, compose, normalize_length
from .config import Settings
from .errors import SonError
from .export import PdfWriter, save_pdf, save_png
from .fonts import is_strokes
from .ink import Pen
from .page import PageOptions, letter, render_page
from .proof import describe_doubts
from .render import HandStyle

# CSV 머리글: 영어와 한글 둘 다 받는다.
_COLUMNS = {
    "name": ("name", "이름", "받는사람", "받는 사람"),
    "relation": ("relation", "관계"),
    "traits": ("traits", "특징"),
    "request": ("request", "요청", "요청사항"),
    "tone": ("tone", "어조", "말투"),
    "length": ("length", "길이"),
    "sender": ("sender", "보내는사람", "보내는 사람"),
    "message": ("message", "문구", "메시지"),
    "greeting": ("greeting", "호칭"),
    "source": ("source", "출처"),
}

MESSAGE_FIELDS = ["no", "name", "greeting", "message", "sender", "source"]


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SonError(f"파일이 없습니다: {path}")
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise SonError(f"머리글이 없는 CSV 입니다: {path}")
        lookup = {}
        for field in reader.fieldnames:
            key = (field or "").strip().lower()
            for canonical, names in _COLUMNS.items():
                if key in names:
                    lookup[field] = canonical
        rows = []
        for raw in reader:
            row = {lookup[k]: (v or "").strip() for k, v in raw.items() if k in lookup}
            if any(row.values()):
                rows.append(row)
    return rows


def read_recipients(path: str | Path, *, default_sender: str = "") -> list[Recipient]:
    rows = _read_rows(Path(path))
    out: list[Recipient] = []
    for i, row in enumerate(rows, start=2):
        if not row.get("name"):
            raise SonError(f"{path} {i}번째 줄: 이름(name)이 비어 있습니다.")
        traits = [t.strip() for t in re.split(r"[,;/|·]", row.get("traits", "")) if t.strip()]
        out.append(
            Recipient(
                name=row["name"],
                relation=row.get("relation", ""),
                traits=traits,
                request=row.get("request", ""),
                tone=row.get("tone", "") or "따뜻하고 담백하게",
                length=normalize_length(row.get("length") or "2"),
                sender=row.get("sender", "") or default_sender,
            )
        )
    if not out:
        raise SonError(f"받는 사람이 한 명도 없습니다: {path}")
    return out


@dataclass
class CardText:
    no: int
    name: str
    greeting: str
    message: str
    sender: str
    source: str = ""


def compose_all(
    recipients: list[Recipient],
    settings: Settings,
    *,
    greeting: str = "{name} 님께",
    offline: bool = False,
    use_cache: bool = True,
    seed: int | None = None,
    jobs: int = 3,
) -> list[CardText]:
    """사람마다 문구를 하나씩 만든다. API 가 느려서 jobs 명씩 동시에 묻는다(순서는 명단 그대로)."""

    def one(item: tuple[int, Recipient]) -> CardText:
        i, r = item
        try:
            msg: Message = compose(r, settings, offline=offline, use_cache=use_cache, seed=seed)[0]
        except SonError as exc:
            # 한 명이 실패해도 나머지는 계속 만든다. 만든 문구는 캐시에 남아 다시 돌리면 이어진다.
            print(f"  [{i}/{len(recipients)}] {r.name} 문구 실패: {str(exc).splitlines()[0]}", file=sys.stderr)
            return CardText(i, r.name, greeting.format(name=r.name), "", r.sender, "error")
        print(f"  [{i}/{len(recipients)}] {r.name} 문구 완성", file=sys.stderr)
        return CardText(i, r.name, greeting.format(name=r.name), msg.text, r.sender, msg.source)

    items = list(enumerate(recipients, start=1))
    if offline or not settings.nvidia_api_key or jobs <= 1:
        return [one(item) for item in items]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(one, items))


def write_messages(cards: list[CardText], path: str | Path) -> Path:
    """엑셀에서 바로 열리도록 BOM 을 붙여 저장한다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=MESSAGE_FIELDS)
        writer.writeheader()
        for c in cards:
            writer.writerow({k: getattr(c, k) for k in MESSAGE_FIELDS})
    return path


def read_messages(path: str | Path) -> list[CardText]:
    cards: list[CardText] = []
    rows = _read_rows(Path(path))
    empty = [row.get("name") or f"{i}번째 줄" for i, row in enumerate(rows, start=1) if not row.get("message")]
    if empty:
        shown = ", ".join(empty[:10]) + (f" 외 {len(empty) - 10}명" if len(empty) > 10 else "")
        raise SonError(f"{path}: 문구(message)가 비어 있습니다: {shown}")
    for i, row in enumerate(rows, start=1):
        cards.append(
            CardText(i, row.get("name", ""), row.get("greeting", ""), row["message"],
                     row.get("sender", ""), row.get("source", ""))
        )
    if not cards:
        raise SonError(f"문구가 한 줄도 없습니다: {path}")
    return cards


def _safe_name(text: str) -> str:
    return re.sub(r"[^\w가-힣-]+", "_", text).strip("_") or "card"


_CLOSINGS = ("드림", "올림", "씀", "배상", "보냄", "가")


def sign(sender: str, closing: str) -> str | None:
    """보내는 사람 뒤에 '드림' 을 붙인다. 이미 맺음말이 있으면 그대로 둔다."""
    sender = sender.strip()
    if not sender or not closing or sender.split()[-1] in _CLOSINGS:
        return sender or None
    return f"{sender} {closing}"


def render_cards(
    cards: list[CardText],
    style: HandStyle,
    pen: Pen,
    options: PageOptions,
    outdir: str | Path,
    *,
    fmt: str = "pdf",
    combined: bool = True,
    date: str | None = None,
    closing: str = "드림",
) -> list[Path]:
    """카드마다 시드를 달리해 한 장씩 그린다. 기울임은 같은 사람이 쓴 것처럼 고정한다."""
    if fmt not in ("pdf", "png"):
        raise SonError(f"형식은 pdf 또는 png 입니다: {fmt}")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    base_seed = style.seed if style.seed is not None else int(np.random.SeedSequence().entropy % (2**31))
    slant = style.slant
    if slant is None:
        slant = style.habits.slant
    if slant is None:
        slant = float(np.random.default_rng(base_seed).uniform(-0.02, 0.06)) * min(style.messiness, 1.5)

    outputs: list[Path] = []
    checks: list[dict[str, str]] = []
    fixed = 0
    together = PdfWriter(outdir / "all_cards.pdf") if fmt == "pdf" and combined else None
    for card in cards:
        print(f"  [{card.no}/{len(cards)}] {card.name} 쓰는 중", file=sys.stderr)
        st = replace(style, seed=base_seed + card.no * 7919, slant=slant)
        row = {"no": str(card.no), "name": card.name, "file": "", "status": "정상", "issues": ""}
        checks.append(row)
        try:
            page = render_page(
                letter(card.message, to=card.greeting or None, sender=sign(card.sender, closing), date=date),
                st, pen, options,
            )
        except SonError as exc:
            row.update(status="실패", issues=str(exc).splitlines()[0])
            continue
        fixed += page.layout.fixed
        issues = check_card(card, page, options.proof and is_strokes(st.font))
        if issues:
            row.update(status="확인 필요", issues=" / ".join(issues))
        path = outdir / f"{card.no:03d}_{_safe_name(card.name)}.{fmt}"
        outputs.append(save_png(page, path) if fmt == "png" else save_pdf([page], path))
        row["file"] = path.name
        if together:
            together.add(page)
    if fixed:
        print(f"  자동 검수: 잘못 읽힌 글자 {fixed}개를 고쳐 썼습니다.", file=sys.stderr)
    write_report(checks, outdir / "report.csv")
    if together and together.pages:
        outputs.append(together.close())
    return outputs


def check_card(card: CardText, page, proof: bool = False) -> list[str]:
    """보내기 전에 사람이 꼭 봐야 할 점을 찾는다."""
    issues = []
    if page.layout.overflow:
        issues.append("글이 넘쳐 일부가 잘림: 문구를 줄이거나 용지를 키우세요")
    if page.layout.missing:
        issues.append("쓸 수 없어 빠진 글자: " + " ".join(sorted(page.layout.missing)))
    if page.layout.doubts:
        issues.append("기계가 잘못 읽은 글자: " + describe_doubts(page.layout.doubts))
    if proof and not page.layout.proofed:
        issues.append("자동 검수를 하지 못함: 글자를 눈으로 확인하세요")
    if page.layout.uncertain:
        issues.append("알아보기 어려울 수 있는 글자: " + " ".join(sorted(page.layout.uncertain)))
    if card.source == "template":
        issues.append("미리 적어 둔 문구라 받는 사람 특징이 없음")
    return issues


def write_report(rows: list[dict[str, str]], path: Path) -> Path:
    """카드마다 정상/확인 필요/실패를 적은 점검표."""
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=["no", "name", "file", "status", "issues"])
        writer.writeheader()
        writer.writerows(rows)
    bad = [r for r in rows if r["status"] != "정상"]
    for r in bad[:20]:
        print(f"    {r['status']}: {r['name']} - {r['issues']}", file=sys.stderr)
    print(f"  점검: 정상 {len(rows) - len(bad)}장, 확인 필요·실패 {len(bad)}장 → {path}", file=sys.stderr)
    return path
