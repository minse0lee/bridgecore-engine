# GPU 서버에서 1장을 처음부터 끝까지 돌리는 순서

목표: 개츠비 1장(310문장)을 번역 → 검증 → 선별 → 재번역 → 최종 확인 → 한국어 편집 → 산출까지 한 번에 돌린다.
이 파이프라인을 실제 GPU에서 돌리는 것은 처음이다. 그래서 3문단짜리 시험(5번)을 먼저 한다.

명령은 모두 묶음을 푼 폴더(`gpu_day`) 안에서 실행한다. 막히면 화면에 나온 글을 그대로 Claude에게 붙여 넣는다.

## 빌리기 전에

- GPU: 11/27·11/28에 쓴 것은 L20 48GB 4장(약 2만 원/시간). H100 80GB 1장이 비어 있으면 그쪽이 더 싸다(11/27 기준 4,700원/시간). 둘 다 코드가 지원한다. H100 1장으로 Gemma를 돌려 본 적은 없다(A100 80GB 1장은 해 봄).
- 디스크: 모델이 약 62GB라 여유 80GB 이상.
- 준비물: Hugging Face 토큰(모델 내려받기), Claude API 키.

## 1. 묶음 올리고 풀기

서버에 `gpu_day_bundle.zip`을 올린 뒤:

```bash
unzip -o gpu_day_bundle.zip && cd gpu_day
```

## 2. 파이썬 환경

```bash
python3 -m venv ~/venv && source ~/venv/bin/activate
pip install -r requirements_gpu.txt
```

터미널을 새로 열면 `source ~/venv/bin/activate`와 `cd gpu_day`를 다시 한다.

## 3. API 키 넣기 (직접 입력)

```bash
nano .env
```

한 줄만 적는다: `ANTHROPIC_API_KEY=키값` → Ctrl+O, Enter, Ctrl+X.
키는 채팅에 붙이지 말고 서버에서 직접 넣는다. 끝나면 9번에서 지운다.

## 4. 모델 내려받기와 점검

```bash
python translation/gatsby_full_gpu.py --download-only     # HF 토큰을 한 번 물어봄(저장하지 않음)
bash gpu_day.sh check
```

`check`에서 볼 것: GPU가 보이는지, 패키지에 "없음"이 없는지, "키가 작동합니다", 모델 "받아 둠", 연결 확인 "통과".

## 5. 3문단 시험 (약 5~10분, API 몇십 원)

```bash
bash gpu_day.sh smoke
```

마지막에 `7 산출`이 나오면 통과. 오류가 나면 여기서 멈추고 `smoke.log`를 Claude에게 보여 준다.

## 6. 1장 전체 (예상 40~60분, API 약 5~8달러)

```bash
bash gpu_day.sh a
bash gpu_day.sh status      # 진행 상황. 몇 분마다 다시 실행해서 본다
```

터미널을 닫아도 계속 돈다. 중간에 끊기면 `bash gpu_day.sh a`를 다시 실행한다(끝난 부분은 다시 하지 않는다).
`status`에 `7 산출`이 보이면 끝이다.

## 7. (선택) 선별 없이 전부 재번역해 비교 (예상 15분 안팎, API 약 1달러)

6번이 끝난 뒤에 한다. 6번의 번역과 검증 결과를 그대로 가져와서, 선별을 거치지 않고 짚인 문장을 전부 재번역하고 다시 확인한다. 선별을 쓴 경우(6번)와 뺀 경우를 같은 자료에서 비교하려는 것이다(12/9 사람 확인에서 선별이 두 묶음을 뚜렷하게 가르지 못했음).

```bash
bash gpu_day.sh all
bash gpu_day.sh status
```

## 8. 결과 내려받기

```bash
bash gpu_day.sh pack
```

만들어진 `gpu_day_result_*.zip` 하나를 내려받아 Claude에게 올린다. API 키 파일은 들어가지 않는다.

## 9. 끝내기

```bash
rm -f .env work_*/.env
```

그다음 서버를 반납한다. 이날만 쓰려고 만든 API 키라면 콘솔에서 삭제한다.

## 알아 둘 것

- 이 묶음에는 검증엔진의 판정 지침과 선별 기준이 들어 있다. 빌린 서버에 몇 시간 올라가 있게 되므로, 반납 전에 폴더째 지우려면 `cd .. && rm -rf gpu_day gpu_day_bundle.zip`.
- 예상 시간과 비용은 11/27·11/28 실행(문장당 번역 약 3초, 검증 문장당 약 1.2센트)에서 어림한 것이다. 한국어 편집은 GPU에서 돌려 본 적이 없다.
- 6번의 방침은 12/9 자동 초안(초안 3개 다수결)에 규칙상 사람이 보는 항목(초안끼리 갈린 말투 4개와 말버릇 old sport)만 사람 값을 넣은 것이다. 수안님이 정한 여섯 항목 중 규칙상 자동으로 넘어가는 것(머틀→톰·윌슨, Owl Eyes)은 일부러 넣지 않았다 — 규칙을 그대로 시험하려는 것이다(민서 결정). 여섯 항목을 반영한 방침 v1은 따로 있고 `bash gpu_day.sh b`로 돌릴 수 있지만 이번 계획에는 없다.
