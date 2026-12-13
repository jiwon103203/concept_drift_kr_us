# 개념 드리프트 적응 실험 — 한국·미국 주식시장 (DDG-DA / MetaDA)

두 논문의 방법을 한국·미국 지수 구성종목의 **일간 횡단면 수익률 예측**에 적용하고 비교하는 코드입니다.

- **DDG-DA**: Li et al., *Data Distribution Generation for Predictable Concept Drift Adaptation*, AAAI 2022
- **MetaDA**: Huang et al., *Incremental Learning of Stock Trends via Meta-Learning with Dynamic Adaptation*, arXiv 2401.03865v3

> **현재 상태.** 요청에 따라 **코드만 제공**합니다. 논문 설정(`configs/paper.yaml`)으로 실제 실험은 돌리지 않았습니다.
> CPU에서 축소 설정(`configs/smoke.yaml`)으로 전체 파이프라인이 끝까지 도는지만 확인했습니다(§9).
> smoke 수치는 학습 epoch이 1~2회뿐이라 **성능 비교에 쓸 수 없습니다.**

---

## 1. 실험 설계

| 항목 | 내용 |
|---|---|
| 시장(유니버스) | KOSPI200(200), KOSDAQ150(151), S&P500(503), Nasdaq-100(101), SOX(30) — 2026-12 기준 **현재** 구성종목 |
| 일평균 종목 수(중앙값) | KOSPI200 157/180/194, KOSDAQ150 91/125/142, S&P500 459/485/498, NDX 82/90/96, SOX 24/25/29 (train/valid/test) |
| 기간 | train 2012-01 ~ 2019-12 · valid 2020-01 ~ 2021-12 · test 2022-01 ~ 2026-11 (약 1,200거래일) |
| 입력 특성 | Qlib **Alpha360**: 60일 × [close, open, high, low, vwap, volume], 가격은 당일 종가로, 거래량은 당일 거래량으로 나눔 → (60, 6) 시퀀스 |
| 전처리 | RobustZScoreNorm(train 구간 median/MAD, ±3 clip) + Fillna(0); 학습 라벨은 CSRankNorm |
| 라벨 | `close[t+2]/close[t+1] − 1` (Qlib 기본). t+2 종가에야 확정되므로 **2일 gap**을 모든 학습/적응 단계에 강제 |
| 예측 모델 | LSTM, GRU, Transformer (Qlib 벤치마크 구조·하이퍼파라미터) |
| 비교 방법 | RR(주기적 재학습), DDG-DA, IL(단순 증분학습), DoubleAdapt(= MetaDA 논문의 MetaIL), MetaDA |
| 평가 | IC, ICIR, RankIC, RankICIR, eAR/eARIR(TopkDropout 포트폴리오의 유니버스 동일가중 대비 초과수익), eMDD; 시장×모델 전체에 대한 Friedman 평균순위 |
| seed | 0~4 (5회 평균 ± 표준편차) |

### Qlib 벤치마크 하이퍼파라미터 (paper 프로필)

| 모델 | 구조 | 학습 |
|---|---|---|
| LSTM / GRU | hidden 64, 2층 | Adam lr 1e-3, batch 800, 최대 200 epoch, early stop 20 |
| Transformer | d_model 64, head 2, 2층, FFN 2048 | Adam lr 1e-4, wd 1e-3, batch 2048, 최대 100 epoch, early stop 5 |

공통: MSE 손실, gradient value clip 3.0, 검증 손실 기준 early stopping 후 best 가중치 복원.

---

## 2. 빠른 시작 (GPU 머신)

```bash
pip install -r requirements.txt
```

CUDA용 torch가 필요하면 위 명령 전에 `pip install torch --index-url https://download.pytorch.org/whl/cu124`처럼 드라이버에 맞는 빌드를 먼저 설치하세요.

가격 데이터는 저장소에 넣지 않았습니다(`.gitignore`). 따로 받은 데이터 스냅샷 `concept_drift_kr_us_data.zip`(2011-06-01 ~ 2026-12-11)을 `concept_drift_kr_us` 폴더의 **상위 폴더**에서 풀면 `concept_drift_kr_us/data/universe`, `concept_drift_kr_us/data/raw`로 합쳐집니다. 스냅샷 없이 새로 받으면 구성종목도 받는 시점 기준이 되므로 결과가 조금 달라질 수 있습니다. 새로 받으려면 다음을 실행하세요. 받은 뒤에는 `data/cache`를 지워야 합니다:

```bash
python -m cdexp.data_fetch --markets all --start 20110601 --end 20261211
```

데이터 파이프라인 점검(시장별 1~2분):

```bash
PYTHONPATH=. python tests/check_data.py sp500
```

실행 1건:

```bash
python -m cdexp.run --config configs/paper.yaml --market sox --model gru --method metada --seed 0
```

전체 그리드(5시장 × 3모델 × 5방법 × 5 seed = 375건). 이어서 실행할 수 있고, 끝난 run은 건너뜁니다:

```bash
python -m cdexp.run_grid --config configs/paper.yaml --gpus 0 --jobs-per-gpu 3
```

GPU가 여러 장이면 `--gpus 0,1,2,3`. 모델이 작아서 한 job이 GPU를 다 쓰지 못하므로 GPU당 3~4 job을 권장합니다. 일부만 돌리려면:

```bash
python -m cdexp.run_grid --config configs/paper.yaml --markets kospi200,kosdaq150 --models gru --methods rr,ddgda --seeds 0 --gpus 0
```

결과 집계(표·그림):

```bash
python -m cdexp.report --profile paper
```

`scripts/run_all.sh`는 데이터 점검 → seed 0 전체 → 중간 리포트 → 나머지 seed → 최종 리포트 순서로 실행합니다:

```bash
GPUS=0,1 JOBS_PER_GPU=3 bash scripts/run_all.sh
```

설정 덮어쓰기는 `--set key=value`(run, run_grid 모두 지원)로 합니다. 예: `--set methods.rr.step=40 --set backtest.close_cost=0.0025`. 설정을 바꾼 실험은 `--set profile=paper_step40`처럼 프로필 이름도 바꿔야 결과 폴더가 섞이지 않습니다.

---

## 3. 디렉터리 구조

```
cdexp/
  data_fetch.py      구성종목·일봉 수집 (Naver, wisereport, Wikipedia, Nasdaq, Yahoo)
  dataset.py         패널 구성, Alpha360 특성(GPU에서 지연 생성), 라벨, 정규화, 구간 분할
  models.py          LSTM / GRU / Transformer (Qlib 구조)
  trainer.py         표준 학습 루프 (가중 MSE, early stopping)
  tasks.py           RR용 rolling task, IL 계열용 incremental task (2일 gap 반영)
  metrics.py         IC 계열, TopkDropout 백테스트, 위험지표
  methods/
    rr.py            Rolling Retrain (+ 표본 가중치 훅 → DDG-DA가 사용)
    ddgda.py         DDG-DA (proxy 선형모델, IC 행렬, TimeWeightMeta)
    incremental.py   IL, DoubleAdapt(Feature/Label adapter + 1차 MAML)
    metada.py        MetaDA (task embedding, GRU task inference, triplet loss, 과거 task 선택)
  run.py             실행 1건 (결과 저장)
  run_grid.py        전체 그리드 스케줄러 (GPU 슬롯, 이어서 실행, MetaDA→DoubleAdapt 의존성)
  report.py          집계표, Friedman 순위, 그림
configs/  paper.yaml (논문 충실) · fast.yaml (축약) · smoke.yaml (동작 확인용)
tests/check_data.py  특성/라벨/정규화/look-ahead 점검
scripts/run_all.sh   전체 실행 → 리포트
examples/smoke_report/  smoke 프로필 리포트 예시 (형식 확인용)
data/     universe/*.csv, raw/<market>/<code>.csv, cache/ (첫 실행 때 생성)
results/<profile>/<market>/<model>/<method>/seed<k>/   실행 결과
report/<profile>/                                       집계 결과
```

### 실행 1건의 출력

| 파일 | 내용 |
|---|---|
| `metrics.json` | IC, ICIR, RankIC, RankICIR, eAR, eARIR, eMDD, 비용 제외 값, 절대 AR/Sharpe, 벤치마크 AR, 회전율, 실행시간 |
| `pred.parquet` | test 기간 (date, code, score, label) |
| `daily.csv` | 일별 IC/RankIC, 포트폴리오·벤치마크 수익률, 비용 |
| `info.json` | task별 학습 로그, DDG-DA meta 학습 곡선, MetaDA 과거 task 선택 이력 등 |
| `run.log` | 실행 로그 |
| `theta0.pt` | (DoubleAdapt만) 오프라인 학습된 Θ⁰ — MetaDA가 재사용 |

### 리포트 출력 (`report/<profile>/`)

`summary.md`(시장별 표: 평균 ± 표준편차, 모델별 최고 방법 굵게), `all_metrics.csv`, `fig_ic_by_market.png`, `fig_friedman_rank.png`(Nemenyi CD 포함), `fig_cum_excess.png`(누적 초과수익).

---

## 4. 설정 프로필

| 프로필 | 용도 | 차이점 |
|---|---|---|
| `paper` | **본 실험** | 논문/Qlib 설정 그대로. RR·DDG-DA는 20거래일마다 처음부터 재학습, seed 5개 |
| `fast` | 빠른 1차 확인(GPU 몇 시간) | RR·DDG-DA는 직전 모델에서 warm start 후 250일 재표본 1 epoch, 기본 학습 15 epoch, Transformer FFN 256, IL 계열 30 epoch, seed 1개 |
| `smoke` | 동작 확인(CPU) | test 2022-01~04, 1~2 epoch |

`fast`/`smoke`는 `base: paper.yaml`을 상속하고 바뀐 값만 덮어씁니다. 결과는 `results/<profile>/`에 따로 저장됩니다.

---

## 5. 계산량 (추정)

- RR과 DDG-DA가 대부분을 차지합니다. test 약 1,200일 ÷ 20 = **약 60개 task**이고, task마다 8년치 sliding window로 모델을 새로 학습합니다.
- 시장 5개를 합친 학습 표본은 task당 약 170만 개입니다(S&P500이 절반 이상).
- IL·DoubleAdapt·MetaDA는 오프라인 학습 한 번 + 온라인 1-step 업데이트라 상대적으로 가볍습니다.
- **대략적인 추정**(A100급 GPU, 직접 재지 않음):
  - seed 1개(5시장 × 3모델 × 5방법)에 약 30 GPU시간 내외입니다.
  - 5 seed 전체는 약 150 GPU시간입니다.
  - GPU당 3~4 job을 동시에 돌리면 실제 소요 시간은 크게 줄어듭니다.
- 정확한 값은 `run.log`의 `[rr task k/60] fit done ... Ns`로 task당 시간을 재서 곱해 보세요. 먼저 `--seeds 0`으로 돌려 보길 권장합니다.
- GPU 메모리는 RNN job이 약 1~2GB, Transformer(FFN 2048) job이 약 4~8GB로 예상합니다(추정).
  - DoubleAdapt·MetaDA는 task 데이터를 `methods.incremental.chunk_size` 단위로 나눠 gradient를 누적합니다. 전체 배치와 같은 결과이며, 메모리 사용만 달라집니다.
  - 메모리가 부족하면 `--set methods.incremental.chunk_size.transformer=1024`, `--set train.eval_batch_size=2048`처럼 줄이세요.
- 참고로 이 CPU(4코어)에서 잰 학습 처리량은 LSTM 약 5.8k, GRU 약 5.7k, Transformer(FFN 2048) 약 0.7k 샘플/초였습니다. 그래서 paper 설정은 CPU로는 SOX 한 시장만 해도 며칠이 걸립니다.

---

## 6. 방법별 구현 메모

**RR** (Qlib `RollingGen`, `ROLL_SD`)
- 20거래일마다 train/valid 창을 함께 밀면서 모델을 새로 학습합니다.
- valid 창은 test 시작 2일 전까지로 잡아 라벨 누출을 막습니다.

**DDG-DA** (Qlib `examples/benchmarks_dynamic/DDG-DA` 구조)
1. LightGBM(Alpha158 벤치마크 파라미터)으로 Alpha360 360개 특성 중 상위 30개를 고릅니다. 횡단면 z-score를 적용해 proxy 특성으로 씁니다.
2. 20일 구간마다 선형모델(OLS)을 적합하고, 일 × 구간 **Spearman IC 행렬**을 만듭니다(internal data).
3. meta 입력 `time_perf`는 최근 30 × 20일의 IC 행렬입니다. 겹치는 구간은 마스킹하고, 행별로 평균을 빼고, NaN은 최댓값으로 채웁니다.
4. `TimeWeightMeta`(linear 30→1, 중심화 × k, 가중치 = exp(tanh·log2))를 학습합니다. 손실은 가중 ridge proxy의 닫힌 해(α=0.01)로 낸 다음 구간 예측의 IC입니다(Adam 1e-3, 30 epoch).
   - meta 학습에는 test 시작 이전 task만 씁니다.
5. 각 RR task에서 meta 모델이 낸 구간 가중치를 표본 가중치로 주고 예측 모델을 학습합니다(Qlib `TimeReweighter`).

**IL**
- 학습 task들로 오프라인 학습한 뒤, valid → test 순서로 15일마다 직전 15일(support)에 Adam 1 step을 적용하고 다음 15일(query)을 예측합니다.
- valid IC로 epoch을 early stopping합니다.

**DoubleAdapt / MetaIL**
- FeatureAdapter: 시점마다 head 8개, cosine gating, 온도 10.
- LabelAdapter: 360차원 입력 → hidden 32 gate. head 가중치 U(0.75, 1.25), bias 1/8. 예측할 때는 역변환을 씁니다.
- 1차 MAML입니다.
  - inner step은 outer Adam 상태를 복사해 Adam 형태로 갱신합니다(`higher` 라이브러리 동작을 모사).
  - outer 손실은 query 손실 + 0.5 · R_la입니다.
- lr 1e-3, adapter lr 1e-2, task 간격 15거래일.
- 오프라인 학습 결과 Θ⁰를 `theta0.pt`로 저장합니다.

**MetaDA**
1. Θ⁰를 DoubleAdapt run에서 불러옵니다. 없으면 직접 학습합니다.
2. Θ⁰에서 encoder를 고정하고 support 표본 임베딩을 계산합니다.
   - attention pooling으로 task embedding을 만듭니다(Eq. 4–5, p=32).
   - GRU(L=10)가 다음 task embedding을 예측하도록 triplet loss(margin 1)로 학습합니다. early stopping은 valid 구간 전체 적응 IC로 합니다.
3. 온라인 단계에서는 예측 임베딩과 가장 가까운 과거 task h*를 찾습니다. 거리가 기준 이하이면 그 데이터 D^{h*}를 support에 더해 적응합니다.
4. test task별 선택 이력은 `info.json`의 `selection`에 남습니다.

---

## 7. 논문과 다른 점 · 가정 (중요)

| 항목 | 이 코드 | 이유 |
|---|---|---|
| 유니버스 | 현재 구성종목 고정 | 과거 시점 구성종목을 무료로 구할 수 없음 → **생존편향**이 있어 절대수익률은 낙관적. 방법 간 비교는 같은 조건 |
| VWAP | (고가+저가+종가)/3 | 무료 소스에 거래대금·VWAP이 없음. 두 시장 모두 같은 근사 |
| 수정주가 | 한국: 네이버 수정주가(분할 반영) / 미국: Yahoo adjclose 비율로 OHLC 조정 | |
| 벤치마크 | 유니버스 동일가중 수익률 | Qlib은 지수(CSI300)를 쓰지만 여기서는 시장 간 일관성을 위해 동일가중 |
| 거래비용 | 매수 0.05%, 매도 0.15% (모든 시장 동일) | Qlib 기본값. 한국 거래세 등을 반영하려면 `backtest.close_cost` 변경 |
| TopkDropout | topk = 종목수 × 1/6, n_drop = topk × 0.1, 전액 투자 | CSI300의 topk 50, n_drop 5 비율을 유니버스 크기에 맞춤 |
| DDG-DA IC loss | 종목 수가 skip_size 미만인 날은 제외, skip_size = min(50, N/2) | SOX처럼 종목이 적은 시장에서 모든 날이 빠지는 것을 막음 |
| 정규화 적합 | train 구간에서 최대 50만 표본으로 median/MAD 계산 | 메모리 절약. 통계량 차이는 무시할 수준 |
| IL 계열 초기화 | 처음부터 학습 (`pretrain_init: false`) | MetaDA 논문 설정. `true`로 바꾸면 표준 학습으로 사전학습 |
| MAML | 1차 근사 + Adam형 inner step | 2차 미분은 비용이 크고 DoubleAdapt 공개 코드도 사실상 1차 |
| MetaDA lookback L | 10 | 논문에 값이 없음 |
| MetaDA attention 차원 p | 32 | 논문에 값이 없음 |
| MetaDA 신뢰도 규칙 | 거리 d* ≤ train task들의 d* 80백분위수일 때만 D^{h*} 사용 | 논문 서술("κ-th percentile")이 모호해서 이렇게 해석 |
| MetaDA 표본 임베딩 | train task 통계로 표준화 후 사용 | 표준화하지 않으면 task 간 거리가 약 0.1로 margin 1보다 훨씬 작아 triplet loss가 margin에 멈춤(검색 정확도 무작위 수준). 표준화 후 손실 0.92 → 0.45, 다음 task 검색 순위 상위 23~30% |

---

## 8. look-ahead 방지

- 라벨 `t`는 t+2 종가에야 확정됩니다. 그래서 날짜 s를 예측하는 모델은 **≤ s−2 날짜의 표본만** 학습·검증·적응에 씁니다.
  - 대상: RR/DDG-DA의 valid 창, IL 계열의 support, DDG-DA의 meta 입력.
  - IL 계열의 query 손실은 다음 task 시작 시점까지 확정된 라벨에만 적용합니다(`qry_known`).
- `tests/check_data.py`가 확인하는 항목:
  - Alpha360 계산을 직접 계산과 대조
  - 라벨 시점
  - CSRankNorm
  - task 경계의 gap

---

## 9. 검증 상태

- `tests/check_data.py`: 5개 시장 모두 통과.
- smoke 프로필(CPU, test 2022-01~04, 1~2 epoch)로 실행이 오류 없이 끝나는지 확인했습니다.
  - SOX: 3모델 × 5방법 15건 전부
  - KOSDAQ150: GRU × 5방법
  - `fast` 프로필의 warm-start 재학습 경로(RR·DDG-DA): SOX GRU
- 그 출력 예시가 `examples/smoke_report/`에 있습니다. 표·그림 형식 확인용이고 수치에는 의미가 없습니다.
- DoubleAdapt의 청크 누적 방식이 전체 배치 계산과 같은지 비교했습니다. 예측 차이는 최대 4e-7입니다.
- CUDA 경로는 GPU가 없어 직접 실행해 보지 못했습니다.
  - 모든 텐서는 `--device` 장치에서 만들도록 작성했고, CPU에서 쓰는 곳은 명시적으로 `.cpu()`를 붙였습니다.
  - GPU에서 처음 돌릴 때는 smoke 프로필로 한 번 확인하세요:

```bash
python -m cdexp.run_grid --config configs/smoke.yaml --markets sox --gpus 0 --jobs-per-gpu 4
```

---

## 10. 해석할 때 주의

- 2022~2026 test 구간이 깁니다(약 5년). 그사이 구성종목이 바뀌어 초기 연도에는 상장 전 종목이 빠집니다. 일별 종목 수는 표 §1을 참고하세요.
- 생존편향 때문에 절대 수익(AR)은 부풀려져 있습니다. 비교는 IC 계열과 **동일가중 대비 초과수익**(eAR) 중심으로 보세요.
- SOX(약 25~30종목)는 횡단면이 작아 IC 분산이 큽니다. seed 간 표준편차와 함께 보세요.
