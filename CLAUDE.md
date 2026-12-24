# CLAUDE.md

## 이 저장소는 무엇인가

**son-hangul** — 한글 문장을 사람이 펜으로 쓴 것 같은 손글씨 이미지·인쇄용 PDF로 그린다.
받는 사람 특징을 넣으면 NVIDIA API 로 맞춤 문구를 만든다 (`handwrite` CLI, 선택적으로 Gradio 웹 화면).
쓰임새: 기업용 손편지(CSV 명단 → 카드 PDF), 게임 텍스처(투명 PNG·노멀맵).

배경 자료: `docs/project-brief.md`, `docs/research.md`, `docs/handwriting-analysis.md`.

## 명령어

```bash
pip install -e ".[dev]"        # 웹 화면까지: ".[web]"
pytest -q                      # 폰트를 못 받으면 해당 테스트는 skip
handwrite render "문장" -o out.png
handwrite compose --name 김하늘 --traits "..." --variants 3   # 키 없으면 미리 적어 둔 문구
handwrite hand sheet -o 쓰기종이.pdf   # 내 글씨: hand add 이름 사진… → render --hand 이름
handwrite batch examples/recipients.csv --page a6 --compose-only -o out
```

## 구조

| 파일 | 책임 |
| --- | --- |
| `sonhangul/realhand.py`, `penbank.py` | 기본 글씨체 `real` — 실제 사람 획(데이터셋)으로 쓰기 |
| `sonhangul/data/readable.json` | 글자마다 쓸 표본 목록. 판독기로 읽히는 것만 담음(`scripts/legibility` 로 다시 만듦, 손으로 고치지 않기) |
| `sonhangul/data/digits.json` | 한 사람이 펜으로 쓴 숫자 표본(`scripts/build_digits.py` 로 다시 만듦, 손으로 고치지 않기) |
| `sonhangul/proof.py` | 자동 검수: 쓴 글자를 판독기로 다시 읽어 틀린 것만 다른 표본으로 바꿈(`--no-proof` 로 끔) |
| `sonhangul/strokesplit.py` | 줄 단위 획을 글자로 나누기. 위 목록을 다시 만들 때만 씀 |
| `sonhangul/versions.py` | 글씨 스타일 10가지: 하나 고르기(`--style neat`), 모두 뽑기(`render --versions`) |
| `sonhangul/scan.py` | 쓰기 종이 사진: 귀퉁이 찾기, 펴기, 잉크를 획으로 바꾸기(numpy·Pillow 만) |
| `sonhangul/myhand.py` | 내 글씨(`--hand`, `my:이름`): 쓰기 종이, 허락 확인, 칸마다 판독, 자모 나누기, 안 쓴 글자 만들기 |
| `sonhangul/fonts.py` | 폰트 글씨체 다운로드·관리 (`fonts/_downloads/`) |
| `sonhangul/jamo.py`, `habits.py` | 자모 분해, 버릇(`--habit`: 자음 크기·모음 길이·기울기 등) |
| `sonhangul/noise.py`, `ink.py`, `paper.py` | 흐트러짐·줄 흔들림, 펜 질감, 종이 |
| `sonhangul/render.py`, `page.py`, `export.py` | 렌더링, 용지 배치(실제 mm 치수), PNG/PDF/텍스처 출력 |
| `sonhangul/compose.py` | LLM 문구 생성 (캐시 `.cache/`, 재시도, 폴백 모델) |
| `sonhangul/batch.py`, `cli.py`, `webui.py` | 명단 일괄 처리, CLI, 웹 화면 |

## 작업 원칙

- **사람 글씨 같음의 기준**: 줄·크기는 고르게, 버릇은 일관되게, 글자 모양만 쓸 때마다 조금씩 다르게.
  전체를 무작위로 흔드는 변경은 "떨리는 글씨"가 되므로 하지 않는다 (근거: `docs/handwriting-analysis.md`).
- `--seed` 가 같으면 결과가 같아야 한다. 무작위성은 시드에서만 나오게 한다.
- `real` 글씨체는 CC BY-SA 4.0 (Korean Handwriting Strokes, Jonathan Baudanza / 글씨 Jo YW). 숫자는 UCI Pen Digits (Alpaydin·Alimoglu, CC BY 4.0). 출처 표시를 지우지 않는다.
- 실존 인물의 글씨다. 그 사람이 직접 쓴 것처럼 속이는 기능은 만들지 않는다.
- 내 글씨 기능은 허락 확인(`myhand.CONSENT`) 없이는 글씨를 만들지 않는다. 이 단계를 없애거나 건너뛰게 하지 않는다. 글씨와 사진을 밖으로 보내지 않는다.
- 커밋 금지: `.env`(API 키), `recipients*.csv`·`messages*.csv`·`out/`(실명 포함), `.cache/`, `hands/`·쓰기 종이 사진(개인의 필적).
- AI 문구는 특징을 넘겨짚어 없던 일을 지어낼 수 있다. 문구 생성과 카드 생성을 나눠 둔 구조(`--compose-only`)를 유지한다.
