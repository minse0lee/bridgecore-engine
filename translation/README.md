# 번역엔진 (MADLAD-400 10B 영→한 LoRA)

- `prep_data.py`: AI Hub 한국어-영어 번역 말뭉치(사회과학)에서 영어 원문 교육 문장으로 학습·검증·평가 분할 저장
  - 학습 = Training 압축의 `source_language == en` · `domain == 교육`, 검증 1,000 / 평가 500 = Validation 압축에서 무작위 (시드 20261104)
  - 열: `en` 영어 원문, `ko` 사람 번역 (`mt`는 한→영 기계번역이라 안 씀)
  - Validation 압축 확인(2026-11-04): CSV 151,316행 중 영어 원문 9,713행(교육 9,653)
- `01_시험학습_MADLAD10B_LoRA.ipynb`: Colab A100에서 메모리·속도 측정용 짧은 학습 → 전체 학습 시간·컴퓨팅 단위 추정 (`build_notebook.py`로 생성)
- `02_본학습_MADLAD10B_LoRA.ipynb`: LoRA 본 학습(검증 손실로 최적 시점 저장·이어서 학습·조기 종료), 학습 전/후 번역을 같은 실행에서 같은 설정으로(학습 전 = `disable_adapter`), AI Hub 평가 500 chrF·BLEU + 부트스트랩, `translate_inputs/*.jsonl` 전후 번역 (`build_notebook_02.py`로 생성)
- `03_설정비교_본학습_v2.ipynb`: 02 보완판 — 모델 커밋 고정·pip freeze·결정적 연산, 검증 300문장 chrF로 최적 시점 선택, 한/영 글자 비율 0.2~1.0 밖 제외, BLEU ko-mecab, 설정 A~D 1에폭 비교(search) → 규칙(A보다 검증 chrF 0.5 초과일 때만 교체)으로 고른 설정 3에폭(final) (`build_notebook_03.py`)
- `inputs/pilot60_src.jsonl`: 파일럿 60문항 원문 (6축 전후 비교용)
- `results/pilot_test_2026-11-04.json`: 시험 학습 결과 (A100 80GB, 스텝당 0.81초, 3에폭 약 3.3시간)
- AI Hub 데이터와 분할 파일은 저장소에 올리지 않는다 (재배포 금지)
- 점검: 작은 무작위 T5로 노트북 코드 전체를 CPU에서 끝까지 실행해 봄 (transformers 5.22, peft 0.21). 10B 실측은 Colab에서
- `04_책번역_lora_v1.ipynb`: 학습 없이 lora_v1로 책 문장 번역(같은 실행에서 학습 전 번역도). 256문장마다 저장, 끊기면 이어서. 256토큰 넘는 문장은 자르지 않고 따로 번역 (`build_notebook_04.py`)
- `epub_tools.py`: EPUB(목차 nav·toc.ncx + 본문 한 번에) → 문장(`extract`, DRM 검사·구텐베르크 라이선스 문구 제외·로마 숫자 장 번호 제외·본문 추출 비율 기록) → 한국어 EPUB 또는 대역 EPUB(`rebuild --mode ko|bilingual`, 목차 링크 유지) · 원문/번역 대조 CSV·TXT(`export`) · 6축 검증용 무작위 표본(`sample`). 테스트 `tests/test_epub_tools.py`(구텐베르크 형식 모의 EPUB 포함), Standard Ebooks 『The Time Machine』으로 확인(1,775문장, 추출 비율 1.0, 재조립 XML 엄격 파싱 통과). 실제 구텐베르크 EPUB은 작업 환경에서 내려받을 수 없어 미확인
- `gemma_translate.py`: Gemma 4 31B 번역 공용 모듈(번역 지침·문단 묶기·JSON 파싱). Claude 번역(`llm_translate.py`)과 같은 지침·문단 단위. OpenAI 호환 API로 단독 실행도 가능
- `05_개츠비번역_gemma4_31b.ipynb`: Colab에서 Gemma 4 31B로 개츠비 1·3장 번역(80GB면 bf16 원본, 40GB면 4비트 자동), 드라이브 없이도 실행 가능 (`build_notebook_05.py`)
- `06_개츠비번역_gemma_설정실험.ipynb`: 문맥 문단 수(2→5)·생각 모드 실험, 설정마다 결과 저장 (`build_notebook_06.py`)
- `07_학습_gemma4_31b_QLoRA.ipynb`: Gemma 4 31B QLoRA 학습(A100 40GB, `splits_v1` 같은 데이터, 개츠비와 같은 문단+JSON 형식), 학습 전후 비교·AI Hub 평가 500 chrF (`build_notebook_07.py`, 실제 GPU 미검증)
- `09_검증엔진_gemma4_31b_dev100.ipynb` (`build_notebook_09.py`): Gemma 4 31B를 검증엔진으로 — 골든셋 dev 100 판정. 입력·변환은 `tools/gemma_judge_io.py`


---

# 영→한 파이프라인 한 번에 실행 (시험판, 2026-12-09)

`en2ko_pipeline.py`가 번역 → 검증 → 선별 → 재번역 → 최종 확인 → 산출을 차례로 실행한다. 파일 머리말에 작업 폴더 구성과 단계별 결과 파일이 적혀 있다.

```bash
python translation/en2ko_pipeline.py --work WORK --init-gatsby                       # 작업 폴더를 개츠비 자료로 채움
python translation/en2ko_pipeline.py --work WORK --chapters I --mt fake --api fake   # 모델·API 없이 연결만 확인
python translation/en2ko_pipeline.py --work WORK --chapters I                        # 실제 실행: GPU 서버 + .env의 API 키
```

- 끊기면 같은 명령으로 다시 실행한다. 끝난 단계와 문장은 다시 하지 않는다.
- 비용이 드는 단계(검증, 선별, 재검증) 앞에서 예상 비용을 보여 주고 묻는다. `--yes`를 주면 묻지 않는다.
- 작업 폴더에 `policy_translate.txt`가 없으면 준비 단계가 Claude로 방침 초안을 만든다. 있는 파일은 덮어쓰지 않는다(`--redo-prepare`로만).
- `--prepare-runs 3`을 주면 초안을 3개 만들어 다수결로 합친다. 이름·어휘 표기는 갈려도 다수결로 자동으로 정한다. 사람이 볼 것은 초안끼리 갈린 말투와 말버릇이고 `decide.md`의 1번에 적힌다. 개표 기록은 `out/0_prepare_votes.json`에 남는다.
- `--hold-for-review`를 주면 사람이 볼 항목이 있을 때 번역 전에 멈춘다. 방침 파일을 고치거나 그대로 두고 같은 명령으로 다시 실행하면 진행한다.
- 한국어 편집은 `--edit`를 줄 때만 실행한다.
- 아직 GPU에서 돌려 보지 않았다. Gemma가 하는 번역·재번역·편집은 가짜 응답으로 연결만 확인했다.
- GPU 서버에서 돌릴 때는 `python tools/gpu_day/make_bundle.py`로 묶음을 만들어 올리고 `GPU_DAY.md`의 순서대로 `bash gpu_day.sh check → smoke → a`를 실행한다.
