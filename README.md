# son-hangul

한글 문장을 **사람이 펜으로 쓴 것 같은 손글씨**로 그려 주는 도구입니다.
받는 사람의 특징을 넣으면 AI가 그 사람만을 위한 따뜻한 한두 마디를 지어 주고, 그 글을 손글씨 이미지나 인쇄용 PDF로 만듭니다.

![실제 획으로 쓴 카드](docs/samples/real.jpg)

기본 글씨체(`real`)로 쓴 카드입니다. 글씨: Jo YW, [Korean Handwriting Strokes](https://huggingface.co/datasets/jbaudanza/korean-handwriting-strokes) (Jonathan Baudanza, CC BY-SA 4.0).

똑같은 문구를 인쇄해 돌린 카드는 정이 없어 보입니다. 이 도구는 두 가지를 바꿉니다.

- **문구**: 받는 사람의 특징을 하나라도 담은 문장을 사람마다 새로 씁니다.
- **글씨**: 줄과 크기는 고르게 두고, 자음을 크게 쓰거나 모음을 짧게 쓰는 식의 일관된 버릇을 입힙니다. 같은 글자도 쓸 때마다 조금씩 달라서 폰트 티가 나지 않습니다.

쓰임새는 크게 둘입니다.

- **기업용 손편지**: 명단(CSV)을 넣으면 한 사람당 카드 한 장을 인쇄용 PDF로 만듭니다.
- **게임 텍스처**: 편지, 쪽지, 낙서 같은 소품을 투명 PNG, 종이 질감 PNG, 노멀맵으로 뽑습니다.

## 실제 손글씨로 쓰기 (`real`, 기본값)

폰트가 아니라 **사람이 스마트펜으로 실제로 쓴 획**으로 글을 씁니다. 같은 글자도 그 사람이 다르게 쓴 여러 표본에서 골라 쓰므로 가장 사람 글씨에 가깝습니다.

```bash
handwrite render "올해도 고마웠어요." -o real.png                    # 실제 손글씨
handwrite render "올해도 고마웠어요." --font nanum-pen -o font.png   # 폰트 글씨체
```

- 처음 한 번 자료(35MB)를 내려받아 준비합니다. 내려받은 뒤 10초쯤 걸리고, 그다음부터는 바로 됩니다.
- 표본에 없는 글자는 그 사람이 쓴 자모를 모아 만듭니다. "뷁"처럼 거의 안 쓰는 글자는 엉성합니다. 숫자는 다른 사람(한 명)이 펜으로 쓴 것을 쓰고, 기호는 자료에 없어 따로 만든 획을 씁니다. 영문은 폰트로 대신합니다.
- **출처 표시가 필요합니다**(CC BY-SA 4.0): *Korean Handwriting Strokes by Jonathan Baudanza (hangul.ink), handwriting by Jo YW, CC BY-SA 4.0*. 숫자는 *Pen-Based Recognition of Handwritten Digits, E. Alpaydin and F. Alimoglu, UCI Machine Learning Repository, [doi:10.24432/C5MG6K](https://doi.org/10.24432/C5MG6K), CC BY 4.0* 에서 골라 다듬었습니다. 제공자는 제품에 써도 된다고 밝혔지만, 인쇄한 카드에도 출처 표시나 같은 조건이 필요한지는 분명하지 않습니다. 회사에서 대량으로 쓰기 전에 확인하세요. 조건이 부담되면 `--font nanum-pen` 처럼 폰트 글씨체를 쓰면 됩니다.
- 실존하는 한 분의 글씨입니다. 그분이 직접 쓴 것처럼 속이는 데 쓰지 마세요.

### 스타일 고르기 (`--style`)

| 이름 | 느낌 | 어울리는 곳 |
|---|---|---|
| `basic` | 자연스러운 실제 손글씨 (기본) | 개인적인 카드, 쪽지 |
| `neat` | 실제 손글씨, 줄이 곧고 크기가 고름 | 직원·고객 카드 |
| `tidy` | 실제 손글씨, 반듯한 글자만 골라 기운 획을 바로잡고 간격을 고르게 함 | 회사 공식 편지, 이름이 중요한 카드 |
| `flow` | 실제 손글씨, 잘 쓰는 사람이 살짝 흘려 쓴 느낌. 줄은 곧고 획이 이어짐 | 감사 편지, 초대장 |
| `casual`, `slanted`, `narrow`, `fountain`, `big-cho`, `small-vowel` | 편하게, 눕혀서, 길쭉하게, 만년필, 자음 크게, 모음 짧게 | 취향대로 |

```bash
handwrite render "진심으로 감사드립니다." --style flow --page a6 -o card.pdf
handwrite batch --messages out/messages.csv --style tidy --page a6 -o out
```

![네 가지 스타일](docs/samples/styles.jpg)

### 자동 검수

카드를 쓰고 나면 기계가 글자를 다시 읽어 보고, 틀리게 읽힌 글자만 다른 모양으로 고쳐 씁니다. 줄바꿈과 나머지 글자는 그대로입니다. 끝까지 못 읽은 글자는 어느 낱말인지 화면과 `report.csv` 에 알려 줍니다. 장당 0.2~2초쯤 더 걸리고, 처음 한 번 판독기(13MB, [PP-OCRv5 korean](https://huggingface.co/monkt/paddleocr-onnx), Apache-2.0)를 내려받습니다. 끄려면 `--no-proof` 를 붙이세요.

- 편지 문장 24줄로 재 보니 잘못 읽힌 글자는 `basic` 0.8%, `neat`·`tidy`·`flow` 0.6% 였습니다. 같은 판독기가 손글씨 폰트도 0.9~1.4% 틀리게 읽습니다. 폰트만큼 읽힌다는 뜻이지, 틀린 글자가 전혀 없다는 뜻은 아닙니다([자세히](docs/handwriting-analysis.md)).
- "빕니다"의 "빕"처럼 판독기가 원래 못 읽는 글자는 확인하지 못하고 넘어갑니다. 영문, 기호, 폰트 글씨체도 검수하지 않습니다.
- 대량으로 인쇄하기 전에는 몇 장을 눈으로 확인하세요.

## 내 글씨로 쓰기 (`--hand`)

쓰기 종이에 글자를 써서 사진을 올리면, 그 글씨로 카드를 씁니다. 글씨 주인의 허락을 확인해야만 만들어집니다.

```bash
handwrite hand sheet -o 쓰기종이.pdf                      # 1) A4 세 장. 실제 크기(100%)로 인쇄
handwrite hand add 대표님 1장.jpg 2장.jpg                  # 2) 다 쓴 종이의 사진. 허락을 받았는지 묻습니다
handwrite render "고맙습니다" --hand 대표님 -o out/card.png  # 3) 그 글씨로 쓰기 (batch, compose 에도 --hand)
handwrite hand drop 대표님 뵈꼼                            # 잘못 배운 글자 지우기
handwrite hand delete 대표님                               # 통째로 지우기
```

![사진에서 배운 글씨](docs/samples/my_hand.jpg)

왼쪽이 원래 글씨, 오른쪽이 쓰기 종이 사진만 보고 배워서 쓴 것입니다. **시험은 손글씨 폰트로 채운 종이를 사진처럼 비틀고 흐리게 만들어서 했습니다. 실제 사람이 쓴 종이를 휴대폰으로 찍은 사진으로는 아직 확인하지 못했습니다.**

- **몇 장을 쓸까**: 첫 장(120자)은 꼭, 둘째 장(자주 쓰는 글자와 숫자)도 쓰기를 권합니다. 첫 장만으로는 틀리게 보이는 글자가 늘어납니다. 셋째 장은 선택입니다. 안 쓴 글자는 쓴 글자의 자음과 모음을 모아 만듭니다.
- **찍는 법**: 검은색이나 파란색 펜으로 쓰고, 네 귀퉁이의 네모가 다 나오게 바로 위에서 찍습니다. 조금 비스듬하거나 거꾸로 찍은 것은 알아서 바로잡습니다. 아이폰의 HEIC 사진은 JPG 로 바꿔 주세요.
- **틀린 글자 막기**: 판독기가 다른 글자로 읽은 칸은 배우지 않습니다. 제대로 쓴 글자도 열에 하나쯤 빠지는데, `--keep 글자들` 로 살릴 수 있습니다. 확인 못 한 글자는 `hands/이름_확인.png` 에 노란 칸으로 나오니 한 번 봐 주세요.
- **개인 정보**: 사진과 글씨는 이 컴퓨터에서만 처리하고 `hands/` 에 저장합니다. 이 폴더는 저장소에 올라가지 않습니다.
- 흘려 쓴 글씨일수록 잘못 배우기 쉽습니다. 많이 인쇄하기 전에 몇 장을 눈으로 확인하세요.

### 여러 버전으로 뽑아 고르기

```bash
handwrite render "올해도 고마웠어요." --to "하늘 님께" --from "서연 드림" --page a6 --landscape --paper plain --versions -o card.png
```

같은 글을 위 스타일 10가지로 모두 씁니다. 하나씩 따로 저장하고, 한 장에 모은 `card_all.png` 도 만듭니다.

![여러 버전](docs/samples/versions.jpg)

실제 글씨와 무엇이 달랐는지는 [분석](docs/handwriting-analysis.md)에 있습니다.

## 폰트를 사람 글씨처럼 보이게 하는 세 가지

`real` 이 아닌 폰트 글씨체에 해당합니다.

글자를 아무렇게나 흔들면 사람 글씨가 아니라 손이 떨리는 글씨가 됩니다. 사람은 줄과 크기는 대체로 고르게 쓰고, 대신 사람마다 일관된 버릇이 있습니다.
손글씨 폰트 7종을 재 보니 ㅇ 크기는 1.7배, 초성 높이는 1.4배까지 차이 나는데 글자 전체의 가로세로 비율은 1.1배도 차이 나지 않았습니다([분석](docs/handwriting-analysis.md)).
그래서 세 가지를 따로 조절합니다.

**1. 버릇 (`--habit`)**: 글 전체에 똑같이 나타나는 습관입니다. 같은 폰트, 같은 문장인데 다른 사람이 쓴 것처럼 보입니다.

![필체 버릇](docs/samples/habits.png)

| 버릇 | 어떤 사람 |
|---|---|
| `big-cho`, `small-cho` | 자음을 크게 / 작게 쓰는 사람 |
| `small-vowel`, `long-vowel` | 모음을 짧게 / 길게 긋는 사람 |
| `big-ieung`, `small-ieung` | ㅇ을 크고 둥글게 / 점처럼 작게 쓰는 사람 |
| `big-jong`, `small-jong` | 받침을 크게 / 작게 쓰는 사람 |
| `narrow`, `wide` | 길쭉하게 / 납작하게 쓰는 사람 |
| `slanted`, `upright` | 오른쪽으로 눕혀 / 꼿꼿하게 쓰는 사람 |
| `random` | 시드로 정한 어떤 한 사람(같은 시드는 늘 같은 사람) |

쉼표로 겹칠 수 있고(`--habit big-cho,small-vowel`), 숫자로 직접 줄 수도 있습니다(`--cho 1.3 --vowel 0.8 --ieung 0.6 --jong 0.9 --glyph-width 0.9 --slant 0.15`).

**2. 흐트러짐 (`--messiness`)**: 쓸 때마다 달라지는 정도입니다. 0 은 폰트 그대로라 같은 글자가 전부 똑같고, 1(기본)은 또박또박 쓴 글씨, 3 은 급하게 쓴 쪽지입니다.

![흐트러짐](docs/samples/messiness.png)

**3. 줄 흔들림 (`--wobble`)**: 줄이 기울고 휘는 정도입니다. 0 은 자를 대고 쓴 듯 곧고, 기본값 1 도 거의 곧습니다.

![줄 흔들림](docs/samples/wobble.png)

## 설치

Python 3.10 이상이 필요합니다.

```bash
git clone https://github.com/ryujeehoo/son-hangul.git
cd son-hangul
pip install -e .            # 웹 화면까지 쓰려면: pip install -e ".[web]"
```

기본 글씨체의 획 자료(35MB)는 처음 쓸 때 내려받아 준비합니다(내려받은 뒤 10초쯤). 폰트 글씨체도 처음 쓸 때 자동으로 내려받습니다(`fonts/_downloads/`). 모두 미리 받으려면 `handwrite fonts --download`.

## 바로 써 보기

```bash
# 글을 손글씨로
handwrite render "오늘도 수고 많으셨어요.\n내일 봬요!" --font gaegu --pen ballpoint --paper lined -o note.png

# 카드 한 장을 인쇄용 PDF로 (A6, 300dpi, 흰 바탕)
handwrite render "한 해 동안 고마웠어요." --page a6 --to "하늘 님께" --from "서연 드림" -o card.pdf

# 버릇을 준 글씨: 자음은 크게, 모음은 짧게 쓰는 사람
handwrite render "늘 건강하세요." --font hi-melody --habit big-cho,small-vowel -o habit.png

# 게임 텍스처: 투명 PNG + 잉크만 + 노멀맵 + 러프니스맵
handwrite render "열쇠는 화분 밑에 뒀어." --pen pencil --width 512 --height 512 --transparent --textures -o note.png
```

`--seed 숫자`를 주면 같은 결과가 다시 나옵니다. 숫자를 바꾸면 같은 글을 "다시 쓴" 것처럼 달라집니다.
`handwrite list` 로 펜·종이·용지 목록을, `handwrite render -h` 로 모든 옵션을 볼 수 있습니다.

## 받는 사람에 맞춘 문구 (AI)

문구는 NVIDIA가 무료로 제공하는 API로 만듭니다.

1. <https://build.nvidia.com> 에 로그인하고, 아무 모델 페이지에서 **Get API Key** 를 누릅니다.
2. `.env.example` 을 `.env` 로 복사하고 `NVIDIA_API_KEY=nvapi-...` 를 채웁니다. `.env` 는 깃에 올라가지 않습니다.

```bash
handwrite compose --name 김하늘 --relation 직원 --traits "올해 입사, 주말마다 등산" \
    --request "한 해 수고했다는 말" --length 2 --variants 3
```

문구 후보 세 개가 나옵니다. `-o card.pdf --page a6 --pick 2` 를 붙이면 두 번째 문구를 바로 카드로 만듭니다.

- 길이: `1`(한 줄), `2`(두 줄), `letter`(짧은 편지)
- 기본 모델은 `nvidia/nemotron-3-ultra-550b-a55b` 입니다(한 번에 20~40초). `.env` 의 `SON_LLM_MODEL` 로 바꿉니다.
- NVIDIA 카탈로그의 모델은 예고 없이 내려갑니다. 기본 모델을 못 쓰게 되면 `SON_LLM_FALLBACKS` 의 모델로 자동으로 넘어갑니다. `handwrite models` 로 지금 올라와 있는 모델을 볼 수 있습니다.
- 같은 입력은 `.cache/` 에 저장해 두고 다시 묻지 않습니다(`--no-cache` 로 끔). 요청이 막히면 간격을 늘려 가며 네 번까지 다시 시도합니다.
- **키가 없으면** 미리 적어 둔 문구에서 고릅니다. 이 문구에는 받는 사람의 특징이 들어가지 않습니다. 화면에 "(미리 적어 둔 문구)"라고 표시됩니다.

## 명단으로 한꺼번에 만들기

[`examples/recipients.csv`](examples/recipients.csv) 처럼 명단을 만듭니다(이름만 필수, 머리글은 한글도 됩니다: 이름, 관계, 특징, 요청, 어조, 길이, 보내는사람).

```bash
# 1) 문구만 먼저 만든다 → out/messages.csv
handwrite batch examples/recipients.csv --page a6 --compose-only -o out

# 2) messages.csv 를 엑셀로 열어 읽어 보고 고친다

# 3) 고친 문구로 카드를 만든다 → 사람마다 PDF 한 장 + all_cards.pdf
handwrite batch --messages out/messages.csv --page a6 -o out
```

카드를 만들면 `out/report.csv` 점검표가 함께 나옵니다. 카드마다 **정상 / 확인 필요 / 실패**와 이유(글이 넘침, 쓸 수 없어 빠진 글자, 알아보기 어려울 수 있는 글자, 특징이 안 들어간 문구)가 적혀 있으니, "확인 필요"만 골라 보면 됩니다.
한 명이 실패해도 멈추지 않습니다. 문구 만들기가 실패한 사람이 있으면 알려 주고, 같은 명령을 다시 실행하면 그 사람만 다시 만듭니다. A6 카드 120장을 인쇄 해상도로 만드는 데 1분쯤 걸렸습니다.

AI가 쓴 문구는 **꼭 사람이 읽어 보고** 보내세요. 특징에서 넘겨짚어 없던 일을 지어낼 때가 있습니다(시험 중에 "손글씨를 좋아함"을 "손글씨로 남겨 주신 메모가 위로가 됐다"로 바꿔 썼고, 하지 말라고 지시해도 고쳐지지 않았습니다). 그래서 문구 만들기와 카드 만들기를 나눠 두었습니다. 한 번에 하려면 `--compose-only` 를 빼면 됩니다.
문구는 세 명씩 동시에 만듭니다(`--jobs`). 예시 명단 5명은 34초 걸렸습니다.
날짜는 `--date "2026. 12. 23."` 로 넣고, 보내는 사람 뒤에는 "드림"이 붙습니다(`--closing` 으로 바꿈).
한 묶음의 카드는 같은 사람이 쓴 것처럼 버릇과 기울임은 같고, 글자 모양은 장마다 조금씩 다릅니다.

> 명단과 문구 파일에는 실제 이름이 들어갑니다. `recipients*.csv`, `messages*.csv`, `out/` 은 `.gitignore` 로 막아 두었습니다.

## 인쇄할 때

- PDF는 실제 치수(A6 = 105×148mm 등)로 만들어집니다. 프린터 설정에서 **"실제 크기"** 로 인쇄하세요.
- PDF의 기본 종이는 `blank`(흰 바탕)입니다. 카드 용지나 편지지에 잉크만 찍히게 하려는 것입니다. 종이 질감까지 인쇄하려면 `--paper plain` 등을 고릅니다.
- 글씨 크기는 `--size-mm` 로 정합니다(기본 6.5mm, A4·A5는 5.5mm). 글이 넘치면 자동으로 줄여 맞춥니다.
- 용지: `a4`, `a5`, `a6`, `b6`, `postcard`(100×148mm), `square`. 가로는 `--landscape`.
- 샘플: [`docs/samples/card_print.pdf`](docs/samples/card_print.pdf)

## 글씨체, 펜, 종이

![폰트](docs/samples/fonts.png)

![펜](docs/samples/pens.jpg)

![종이](docs/samples/papers.jpg)

| 종이 | 용도 |
|---|---|
| `blank` | 흰 바탕. 실제 카드에 인쇄할 때 |
| `plain` | 미색 무지 |
| `lined`, `grid` | 줄 노트, 모눈. 글씨가 줄 위에 앉습니다 |
| `kraft`, `aged` | 크라프트, 낡은 종이 |
| `transparent` | 배경 없음(투명 PNG) |

## 게임 텍스처

![게임 텍스처](docs/samples/game_texture.jpg)

왼쪽부터 낡은 종이 쪽지, 투명 잉크를 다른 배경에 올린 것, 노멀맵입니다.
`--textures` 를 주면 `이름.png` 옆에 `이름_ink.png`(투명 배경 잉크), `이름_normal.png`(펜이 눌린 홈), `이름_roughness.png` 가 함께 나옵니다.
`--messiness 2.5 --wobble 2.5` 처럼 올리면 급하게 쓴 쪽지 느낌이 납니다. `--color "#7a1f1f"` 로 잉크 색을 바꿀 수 있습니다.

## 웹 화면

```bash
pip install -e ".[web]"
handwrite web          # http://127.0.0.1:7860
```

글을 넣고 글씨체·펜·종이·크기·버릇·흐트러짐을 바꿔 가며 미리 보고, PNG와 PDF로 내려받습니다. 문구 만들기와 [내 글씨 넣기](#내-글씨로-쓰기---hand)도 여기서 할 수 있습니다.

## 파이썬에서 쓰기

```python
from sonhangul.ink import get_pen
from sonhangul.page import PageOptions, letter, page_pixels, render_page
from sonhangul.render import HandStyle
from sonhangul.export import save_pdf

w, h = page_pixels("a6", 300)
page = render_page(
    letter("한 해 동안 고마웠어요.", to="하늘 님께", sender="서연 드림"),
    HandStyle(size=77, seed=1),  # 폰트 글씨체는 font="nanum-pen"
    get_pen("gel"),
    PageOptions(width=w, height=h, paper="blank", valign="center"),
)
save_pdf([page], "card.pdf")
```

## 지금 되는 것과 안 되는 것

- 됩니다: 한글·영문·숫자·문장부호 렌더링, 펜 6종, 종이 7종, PNG/PDF/텍스처 내보내기, 명단 일괄 처리, 웹 화면.
- AI 문구 생성은 2026-11-16 에 실제 NVIDIA API 로 명단 5명을 끝까지 돌려 확인했습니다. 무료 API 라 모델과 시간대에 따라 한 번에 몇 초에서 몇 분까지 걸립니다.
- 글씨체는 실제 손글씨(`real`) 하나와 아래 폰트 7종 안에서 고릅니다. 내 글씨를 사진으로 넣는 기능은 만든 사진으로만 시험했고 실제 사진으로는 아직 확인하지 못했습니다. 조사한 내용은 [`docs/research.md`](docs/research.md)에 있습니다.
- 폰트에 없는 글자(이모지, 일부 특수문자)는 건너뛰고 경고합니다. Gaegu 는 자주 쓰는 2,350자만 있어서 나머지 글자는 다른 폰트로 채웁니다.
- 글자를 이어 쓰는 흘림체, 획 순서에 따른 잉크 변화는 표현하지 못합니다(폰트 윤곽선에는 획 순서가 없습니다).
- 버릇은 자모의 크기와 위치만 바꿉니다. ㄹ을 흘려 쓰는 식의 자모 모양 버릇은 없습니다. 획이 서로 붙은 글자(폰트에 따라 14~26%)는 자모를 정확히 가르지 못해 버릇이 덜 정확하게 들어갑니다.
- 버릇의 범위는 폰트 7종을 재서 정했습니다. 간격은 실제 사람 한 명의 글씨를 재서 맞췄습니다.

## 폰트와 라이선스

폰트 파일은 이 저장소에 들어 있지 않습니다. 실행할 때 [Google Fonts 저장소](https://github.com/google/fonts/tree/main/ofl)에서 내려받으며, 모두 **SIL Open Font License 1.1** 입니다(상업적 사용과 인쇄물 제작 가능, 폰트 파일만 따로 파는 것은 금지).

| 이름 | 폰트 | 느낌 |
|---|---|---|
| `nanum-pen` | Nanum Pen Script | 빠르게 흘려 쓴 펜 글씨 |
| `nanum-brush` | Nanum Brush Script | 붓펜 |
| `gaegu` | Gaegu | 동글동글한 메모 글씨 |
| `hi-melody` | Hi Melody | 또박또박 쓴 글씨 |
| `gamja` | Gamja Flower | 귀엽고 둥근 글씨 |
| `poor-story` | Poor Story | 삐뚤빼뚤한 낙서 글씨 |
| `single-day` | Single Day | 얇은 사인펜 글씨 |

## 이렇게는 쓰지 마세요

이 도구는 "손으로 쓴 느낌"을 내는 도구입니다. 내 글씨 기능은 본인이 직접 쓰거나 허락한 글씨에만 쓰세요. 프로그램은 허락을 물어볼 뿐 정말인지 확인하지는 못합니다.
실존 인물의 필체나 서명을 본인 동의 없이 흉내 내거나, 본인이 직접 쓴 문서인 것처럼 속이는 데(계약서, 각서, 자필 증명 등) 쓰지 마세요.
받는 사람이 "직접 썼느냐"고 물으면 사실대로 답할 수 있는 범위에서 쓰기를 권합니다.

## 개발

```bash
pip install -e ".[dev]"
pytest                          # 테스트 (API는 가짜로 대체, 폰트는 처음 한 번 내려받음)
python scripts/make_samples.py  # README 샘플 다시 만들기
python scripts/analyze_fonts.py # 폰트별 자모 비율 재기
```

```
sonhangul/
  fonts.py    폰트 내려받기, 글리프 윤곽선, 대체 폰트
  jamo.py     글리프를 초성·중성·종성으로 나누기
  habits.py   필체 버릇(자모 크기, 폭, 기울임)
  penbank.py  실제 획 자료를 내려받아 글자별로 모으기
  data/readable.json  글자마다 쓸 표본 목록(판독기로 읽히는 것만)
  strokesplit.py  줄 단위 획을 글자로 나누기(목록을 다시 만들 때만)
  realhand.py 실제 획으로 쓰기
  versions.py 글씨 스타일
  render.py   글자 배치(흐트러짐, 줄 흔들림)와 래스터화
  ink.py      펜 프리셋, 필압·농도·결
  paper.py    종이 질감, 잉크 합성
  page.py     용지 규격, 자동 맞춤, 한 장 만들기
  export.py   PNG, 노멀맵, PDF
  compose.py  NVIDIA API 문장 생성, 캐시, 재시도
  batch.py    명단 → messages.csv → 카드
  cli.py      handwrite 명령
  webui.py    Gradio 화면
```
