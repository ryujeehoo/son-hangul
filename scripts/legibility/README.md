# 읽히는 표본 고르기

`sonhangul/data/readable.json`(글자마다 어느 획을 쓸지 적은 목록)을 만든 과정이다. 평소에는 돌릴 일이 없다.

작업 폴더를 `SON_WORK` 로 정하고 차례로 실행한다. 추가로 `jax`, `onnxruntime` 이 필요하다. CPU 4개에서 모두 합쳐 40분쯤 걸렸다.

1. `split.py` 줄 단위 획을 글자로 나눈다.
2. `gen.py`, `train.py` 한글 폰트 34종으로 판독기를 학습한다. 학습에 쓰지 않은 두 폰트에서 97.4%, 91.6% 를 맞혔다.
3. `verify.py` 로 표본을 읽히고, `choose.py` 로 고른다. 펜 굵기·기울기를 바꿔도 읽혀야 하고, `vowel.py` 의 모음 규칙도 지켜야 한다. 모자란 글자는 읽히는 자모로 조합해 같은 시험을 치른다(`pick.py` 의 함수를 쓴다). 결과 `stage1.json` 을 `sonhangul/data/readable.json` 으로 옮긴다.
4. `words.py` 는 표본을 단어 속에, `blame.py 3000` 은 문장 속에 넣어 외부 판독기(PP-OCRv5 korean, Apache-2.0)로 읽히고 틀린 글자를 표본까지 추적한다. `prune.py w` 로 자주 틀리는 표본을 뺀다.
5. `refill.py` 로 표본이 모자라게 된 글자를 채운다. 순서는 파일 첫 줄에 있다.
6. `compound.py` 는 ㅘ·ㅚ·ㅟ·ㅢ 가 든 글자를 '조'+'ㅏ' 처럼 통째로 붙여 다시 만든다. 결과는 `refill.py` 로 넣는다(`add 뵈되` 처럼 적은 글자는 기존 표본을 버리고 바꾼다).
7. `sent.py` 편지 문장으로 확인한다.

목록이 바뀔 때마다 `.cache/penbank/bank_v*.pkl` 을 지워야 새 목록으로 다시 만들어진다. 새 목록을 배포할 때는 `penbank.py` 의 `BANK_VERSION` 을 올린다.

한 번 쓰고 정리한 연구용 스크립트라 다듬어져 있지 않다. 저장소에 넣으면서 경로만 `SON_WORK` 로 바꿨고, 바꾼 뒤 전체를 처음부터 다시 돌려 보지는 않았다. 문장부호(`marks`) 표본은 1번 결과에서 평균 모양에 가까운 것 12개씩을 골랐다.
학습 자료: Korean Handwriting Strokes (Jonathan Baudanza, 글씨 Jo YW, CC BY-SA 4.0), Google Fonts 의 한글 폰트.
