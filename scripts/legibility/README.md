# 읽히는 표본 고르기

`sonhangul/data/readable.json`(글자마다 어느 획을 쓸지 적은 목록)을 만든 과정이다. 평소에는 돌릴 일이 없다.

작업 폴더를 `SON_WORK` 로 정하고 차례로 실행한다. 추가로 `jax`, `onnxruntime` 이 필요하다. CPU 4개에서 모두 합쳐 40분쯤 걸렸다.

1. `split.py` 줄 단위 획을 글자로 나눈다.
2. `gen.py`, `train.py` 한글 폰트 34종으로 판독기를 학습한다. 학습에 쓰지 않은 두 폰트에서 97.4%, 91.6% 를 맞혔다.
3. `verify.py`, `pick.py`, `rest.py` 표본을 읽혀 고르고, 모자란 글자는 읽히는 자모로 조합해 다시 읽힌다.
4. `words.py`, `round2.py` 고른 표본을 실제 단어 속에 넣어 외부 판독기(PP-OCRv5 korean, Apache-2.0)로 다시 읽힌다.
5. `sent.py` 편지 문장으로 확인한다.

한 번 쓰고 정리한 연구용 스크립트라 다듬어져 있지 않다. 저장소에 넣으면서 경로만 `SON_WORK` 로 바꿨고, 바꾼 뒤 전체를 처음부터 다시 돌려 보지는 않았다. 문장부호(`marks`) 표본은 1번 결과에서 평균 모양에 가까운 것 12개씩을 골랐다.
학습 자료: Korean Handwriting Strokes (Jonathan Baudanza, 글씨 Jo YW, CC BY-SA 4.0), Google Fonts 의 한글 폰트.
