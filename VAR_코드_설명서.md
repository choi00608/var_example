# VAR (Visual AutoRegressive Modeling) 구현 코드 설명서

> **논문**: *Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction* (Tian et al., 2024)

---

## 목차

1. [프로젝트 구조](#1-프로젝트-구조)
2. [VAR의 핵심 아이디어](#2-var의-핵심-아이디어)
3. [전체 파이프라인 흐름도](#3-전체-파이프라인-흐름도)
4. [모듈별 상세 설명](#4-모듈별-상세-설명)
   - [4.1 MultiScaleQuantizer](#41-multiscalequantizermock)
   - [4.2 VARTransformer](#42-vartransformermock)
5. [학습 파이프라인](#5-학습training-파이프라인)
6. [추론 파이프라인](#6-추론inference-파이프라인)
7. [텐서 Shape 추적표](#7-텐서-shape-추적표)
8. [실제 논문과의 차이점](#8-실제-논문과의-차이점)

---

## 1. 프로젝트 구조

```
var_implement/
├── multi_scale_quant.py      # 핵심 1: 다중 스케일 잔차 양자화기
├── next_scale_ar.py           # 핵심 2: Next-Scale 자기회귀 트랜스포머
├── train_infer_example.py     # 학습 + 추론 통합 파이프라인 예제
├── requirements.txt           # 의존성 (torch, numpy)
└── .venv_implement/           # Python 가상 환경
```

---

## 2. VAR의 핵심 아이디어

기존 이미지 생성 자기회귀(AR) 모델은 **토큰 하나씩** 순차적으로 생성합니다.
예를 들어 16×16 해상도면 **256번** 루프를 돌아야 합니다.

VAR은 이 방식을 완전히 바꿉니다:

| 방식 | 생성 단위 | 루프 횟수 (16×16 기준) |
|------|----------|----------------------|
| 기존 AR (GPT 스타일) | 토큰 1개 | **256회** (=16×16) |
| **VAR (Next-Scale)** | **스케일 맵 전체** (1×1, 2×2, ...) | **4회** (=스케일 수 K) |

### 두 가지 핵심 구성 요소

```
┌─────────────────────────────────────────────────────────┐
│                    VAR 프레임워크                          │
│                                                         │
│  ┌───────────────────┐    ┌───────────────────────┐     │
│  │  핵심 1            │    │  핵심 2                │     │
│  │  다중 스케일       │───▶│  Next-Scale            │     │
│  │  잔차 양자화기     │    │  자기회귀 트랜스포머    │     │
│  │  (Quantizer)      │    │  (AR Transformer)      │     │
│  └───────────────────┘    └───────────────────────┘     │
│                                                         │
│  • 이미지를 이산 토큰       • 토큰 시퀀스를 스케일        │
│    시퀀스로 변환              단위로 예측/생성             │
└─────────────────────────────────────────────────────────┘
```

---

## 3. 전체 파이프라인 흐름도

### 학습 시 (Training)

```mermaid
flowchart TD
    A["입력 이미지 특징맵 f_real"] --> B["Quantizer.img_to_idxBl"]
    B --> C["정답 토큰 시퀀스 gt_idx_list"]
    C --> D["VARTransformer.forward"]
    D --> E["Cross Entropy Loss"]
    E --> F["loss.backward"]
    F --> G["optimizer.step"]

    style A fill:#4A90D9,color:#fff
    style B fill:#7B68EE,color:#fff
    style C fill:#F5A623,color:#fff
    style D fill:#7B68EE,color:#fff
    style E fill:#D0021B,color:#fff
    style F fill:#417505,color:#fff
    style G fill:#417505,color:#fff
```

### 추론 시 (Inference)

```mermaid
flowchart TD
    A["SOS 토큰"] --> B["VARTransformer.autoregressive_infer"]
    B --> C["생성된 토큰 시퀀스 generated_idx_list"]
    C --> D["Quantizer.reconstruct_from_indices"]
    D --> E["복원된 특징맵 f_hat"]

    style A fill:#4A90D9,color:#fff
    style B fill:#7B68EE,color:#fff
    style C fill:#F5A623,color:#fff
    style D fill:#7B68EE,color:#fff
    style E fill:#50E3C2,color:#333
```

---

## 4. 모듈별 상세 설명

### 4.1 MultiScaleQuantizer

> 📁 파일: `multi_scale_quant.py`
>
> 역할: 연속(Continuous) 특징맵을 **이산(Discrete) 토큰 시퀀스**로 변환하는 양자화기

#### 클래스 계층 및 함수 호출 관계

```
MultiScaleQuantizer(nn.Module)
│
├── __init__(vocab_size, embed_dim, patch_nums)
│   └── self.embedding = nn.Embedding(4096, 32)  ← 코드북(Codebook)
│
├── quantize(z)                         ← 단일 스케일 양자화 (내부 헬퍼)
│   ├── L2 거리 계산 (z와 코드북 벡터들 사이)
│   ├── argmin으로 가장 가까운 코드북 인덱스 선택
│   └── 반환: (양자화된 벡터 z_q, 인덱스 indices)
│
├── img_to_idxBl(f_real)                ← [학습용] 정답 토큰 시퀀스 추출
│   ├── for pn in (1, 2, 3, 4):
│   │   ├── F.interpolate(residual → pn×pn)   ← 다운샘플링
│   │   ├── self.quantize(res_pn)               ← 양자화
│   │   ├── F.interpolate(z_q → 원래 해상도)    ← 업샘플링 복원
│   │   ├── f_hat += z_q_up                     ← 누적
│   │   └── residual = f_real - f_hat           ← 잔차 갱신
│   └── 반환: (idx_list, h_BChw_list, f_hat)
│
└── reconstruct_from_indices(idx_list)  ← [추론용] 토큰 → 특징맵 복원
    ├── for i, pn in enumerate(patch_nums):
    │   ├── embedding(indices)           ← 인덱스 → 벡터 복원
    │   ├── F.interpolate(→ 최종 해상도)  ← 업샘플링
    │   └── f_hat += f_hat_up            ← 누적 합산
    └── 반환: f_hat (최종 복원 특징맵)
```

#### `quantize()` 상세 작동 원리

가장 가까운 코드북 벡터를 찾는 과정입니다:

```
입력 벡터 z  ──────────┐
                       ▼
            ┌──────────────────┐
            │  코드북 (4096개)  │
            │  v₀ v₁ v₂ ... v₄₀₉₅ │
            └──────────────────┘
                       │
         L2 거리 계산: d(z, vᵢ) = ‖z‖² + ‖vᵢ‖² - 2⟨z, vᵢ⟩
                       │
                       ▼
              argmin → 인덱스 742 선택
                       │
                       ▼
              z_q = v₇₄₂  (양자화된 벡터)
```

#### `img_to_idxBl()` 잔차 양자화 과정

핵심은 **잔차(Residual)**를 점점 세밀한 스케일에서 양자화하는 것입니다:

```
스케일 1 (1×1):  f_real을 1×1로 축소 → 양자화 → 업샘플링 복원 → f_hat₁
                 residual₁ = f_real - f_hat₁  (큰 구조는 잡았지만 세부 손실)
                     │
                     ▼
스케일 2 (2×2):  residual₁을 2×2로 축소 → 양자화 → 업샘플링 복원
                 f_hat₂ = f_hat₁ + z_q₂_up
                 residual₂ = f_real - f_hat₂  (더 세밀해짐)
                     │
                     ▼
스케일 3 (3×3):  residual₂를 3×3으로 축소 → 양자화 → 업샘플링 복원
                 f_hat₃ = f_hat₂ + z_q₃_up
                 residual₃ = f_real - f_hat₃
                     │
                     ▼
스케일 4 (4×4):  residual₃를 4×4로 축소 → 양자화 → 업샘플링 복원
                 f_hat₄ = f_hat₃ + z_q₄_up  ← 최종 복원
```

> 비유: 화가가 그림을 그릴 때, 처음에 큰 붓으로 전체 구도를 잡고(1×1),
> 점점 작은 붓으로 세부 디테일을 채워나가는(2×2 → 3×3 → 4×4) 것과 동일합니다.

---

### 4.2 VARTransformer

> 📁 파일: `next_scale_ar.py`
>
> 역할: 스케일 단위로 토큰을 **자기회귀적으로 예측/생성**하는 트랜스포머

#### 클래스 계층 및 함수 호출 관계

```
VARTransformer(nn.Module)
│
├── __init__(quantizer, embed_dim)
│   ├── self.transformer_block = nn.Linear(32, 32)   ← 더미 트랜스포머
│   ├── self.head = nn.Linear(32, 4096)              ← 로짓 출력 헤드
│   └── self.sos = nn.Parameter(randn(1, 1, 32))     ← 시작 토큰
│
├── forward(idx_list)                    ← [학습] Teacher Forcing 방식
│   ├── next_token_map = SOS 토큰
│   ├── for si, pn in enumerate(patch_nums):
│   │   ├── transformer_block(next_token_map)  ← 트랜스포머 처리
│   │   ├── head(x) → logits                   ← 로짓 계산
│   │   ├── cross_entropy(logits, target_idx)   ← Loss 계산
│   │   ├── cross_entropy(logits, target_idx)   ← Loss 계산
│   │   ├── total_loss += loss
│   │   └── 다음 스케일 입력 생성 (정답 토큰 임베딩 → 업샘플링) 및 컨텍스트 누적(Concat)
│   │       ※ Teacher Forcing: 예측값이 아닌 정답을 누적하여 다음 입력으로 사용
│   └── 반환: total_loss
│
└── autoregressive_infer(B)              ← [추론] 실제 생성 (자기회귀)
    ├── context = SOS 토큰
    ├── for si, pn in enumerate(patch_nums):
    │   ├── transformer_block(context)  ← 누적 컨텍스트 처리
    │   ├── head(x_current) → logits    ← 최신 스케일 로짓 계산
    │   ├── argmax(logits) → idx        ← 토큰 선택 (샘플링)
    │   └── 다음 스케일 입력 생성 (예측값 임베딩 → 업샘플링) 및 컨텍스트 누적(Concat)
    │       ※ 자기회귀: 자신의 예측값을 누적하여 다음 입력으로 사용
    └── 반환: generated_idx_list
```

#### `forward()` vs `autoregressive_infer()` 핵심 차이

두 함수의 구조는 거의 동일하지만, **다음 스케일에 넘겨주는 입력**이 다릅니다:

```
                    forward() [학습]                 autoregressive_infer() [추론]
                    ─────────────────                ──────────────────────────────
다음 입력 구성:      정답(target_idx) 임베딩          자기 예측값(idx) 임베딩
                    = Teacher Forcing               = Autoregressive
Loss 계산:          ✅ cross_entropy                 ❌ (없음)
토큰 선택:          (Loss만 계산)                    argmax로 선택
```

#### 스케일별 자기회귀 생성 흐름 (추론)

```
스케일 1 (1×1)          스케일 2 (2×2)         스케일 3 (3×3)        스케일 4 (4×4)
┌───┐                   ┌───┬───┐              ┌───┬───┬───┐         ┌───┬───┬───┬───┐
│SOS│──Transformer──▶   │ t │ t │              │ t │ t │ t │         │ t │ t │ t │ t │
└───┘   + Head          │ t │ t │──Trans──▶    │ t │ t │ t │──Trans─▶│ t │ t │ t │ t │
  │     + argmax        └───┴───┘  +Head       │ t │ t │ t │  +Head  │ t │ t │ t │ t │
  │       │               │        +argmax     └───┴───┴───┘ +argmax │ t │ t │ t │ t │
  ▼       ▼               ▼          │              │    │           └───┴───┴───┴───┘
idx₁   embed →          idx₂     embed →          idx₃  embed →       idx₄ (최종)
(1개)  업샘플링          (4개)    업샘플링          (9개) 업샘플링       (16개)
       → 2×2                     → 3×3                  → 4×4
```

> **중요**: 같은 스케일 내의 토큰들은 **병렬로** 한꺼번에 예측됩니다.
> 루프는 스케일 수(K=4)만큼만 돕니다. 이것이 VAR의 속도 이점입니다.

---

## 5. 학습(Training) 파이프라인

> 📁 파일: `train.py`

### 단계별 실행 흐름

```python
# ① 모델 초기화
vqvae = VQVAE(...)  # 공식 VQ-VAE 활용
ar_model  = VARTransformer(...)
optimizer = optim.Adam(ar_model.parameters(), lr=1e-3)

# ② CIFAR-10 'ship' 클래스 데이터 로드
trainset = torchvision.datasets.CIFAR10(...)
ship_indices = [i for i, t in enumerate(trainset.targets) if t == 8]
trainloader = DataLoader(Subset(trainset, ship_indices), ...)

# ③ VQ-VAE를 통해 정답 시퀀스 추출
gt_idx_list = vqvae.img_to_idxBl(inputs)
#   → gt_idx_list = [인덱스(B,1), 인덱스(B,4), 인덱스(B,9), 인덱스(B,16)]

# ④ 순전파 + Loss 계산 (Teacher Forcing, 스케일별 컨텍스트 누적)
loss = ar_model(gt_idx_list)       # forward() 호출

# ⑤ 역전파 + 가중치 업데이트
loss.backward()
optimizer.step()
```

### 함수 호출 스택

```
main()
 ├── quantizer.img_to_idxBl(f_real)          ← 정답 추출
 │   └── quantizer.quantize(res_pn)          ← 스케일별 양자화 (×4회)
 │
 ├── ar_model(gt_idx_list)                    ← PyTorch가 forward() 호출
 │   └── ar_model.forward(gt_idx_list)
 │       ├── self.transformer_block(...)       ← 트랜스포머 처리 (×4회)
 │       ├── self.head(x)                      ← 로짓 산출 (×4회)
 │       ├── F.cross_entropy(logits, target)   ← Loss 계산 (×4회)
 │       └── quantizer.embedding(target_idx)   ← 정답 임베딩 (×3회, Teacher Forcing)
 │
 ├── loss.backward()                           ← 자동 미분 → 기울기 계산
 └── optimizer.step()                          ← 가중치 업데이트
```

---

## 6. 추론(Inference) 파이프라인

> 📁 파일: `infer.py`

### 단계별 실행 흐름

```python
ar_model.eval()
with torch.no_grad():
    # ① SOS 토큰에서 시작하여 스케일별 토큰 생성 (컨텍스트 누적)
    generated_idx_list = ar_model.autoregressive_infer(B=4)
    #   → [인덱스(B,1), 인덱스(B,4), 인덱스(B,9), 인덱스(B,16)]

    # ② 생성된 토큰들로 픽셀 이미지 복원 (VQ-VAE 사용)
    # 실제 구현체에서는 vqvae의 디코더를 거쳐 최종 이미지를 생성합니다.
    generated_img = vqvae.idxBl_to_reconstructed_img(generated_idx_list)
    #   → generated_img.shape = (4, 3, 256, 256)
```

### 함수 호출 스택

```
main()
 ├── ar_model.autoregressive_infer(B=2)           ← 토큰 생성
 │   ├── self.transformer_block(next_token_map)   ← 트랜스포머 (×4회)
 │   ├── self.head(x) → logits                    ← 로짓 (×4회)
 │   ├── torch.argmax(logits) → idx               ← 토큰 선택 (×4회)
 │   └── quantizer.embedding(idx) + 업샘플링       ← 다음 입력 구성 (×3회)
 │
 └── quantizer.reconstruct_from_indices(idx_list)  ← 토큰 → 특징맵
     └── quantizer.embedding(indices) + 업샘플링 + 합산 (×4회)
```

---

## 7. 텐서 Shape 추적표

`patch_nums = (1, 2, 3, 4)`, `B=2`, `C=32`, `vocab_size=4096` 기준

### img_to_idxBl() (양자화 과정)

| 스케일 (pn) | 입력 residual | 다운샘플 res_pn | 양자화 z_q | indices | 업샘플 z_q_up |
|:-----------:|:-------------:|:---------------:|:----------:|:-------:|:-------------:|
| 1 | (2,32,16,16) | (2,32,1,1) | (2,32,1,1) | (2,1) | (2,32,16,16) |
| 2 | (2,32,16,16) | (2,32,2,2) | (2,32,2,2) | (2,4) | (2,32,16,16) |
| 3 | (2,32,16,16) | (2,32,3,3) | (2,32,3,3) | (2,9) | (2,32,16,16) |
| 4 | (2,32,16,16) | (2,32,4,4) | (2,32,4,4) | (2,16) | (2,32,16,16) |

### forward() / autoregressive_infer() (트랜스포머 과정)

| 스케일 (pn) | 누적 컨텍스트 (context) | x (트랜스포머 출력) | x_current_scale | logits | idx/target |
|:-----------:|:-----------------------:|:-------------------:|:---------------:|:------:|:----------:|
| 1 | (2,1,32) [SOS] | (2,1,32) | (2,1,32) | (2,1,4096) | (2,1) |
| 2 | (2,5,32) [SOS+1x1] | (2,5,32) | (2,4,32) | (2,4,4096) | (2,4) |
| 3 | (2,14,32) [SOS+1x1+2x2] | (2,14,32) | (2,9,32) | (2,9,4096) | (2,9) |
| 4 | (2,30,32) [SOS+...+3x3]| (2,30,32) | (2,16,32)| (2,16,4096)| (2,16) |

---

## 8. 실제 논문과의 차이점

현재 구현은 VAR의 핵심 **알고리즘 흐름**을 이해하기 위한 Mock(뼈대) 구현입니다.
실제 논문의 전체 시스템과 비교하면 다음과 같은 차이가 있습니다:

| 구성 요소 | 현재 Mock 구현 | 실제 VAR 논문 |
|----------|--------------|-------------|
| **트랜스포머** | `nn.Linear` (단일 선형 레이어) | Multi-Head Self-Attention + MLP + AdaLN (수십 레이어) |
| **양자화기** | 단순 L2 nearest neighbor | VQVAE-2 기반, EMA 업데이트, commitment loss |
| **이미지 인코더** | 없음 (랜덤 텐서 사용) | CNN 인코더 (이미지 → 잠재 특징맵) |
| **이미지 디코더** | 없음 | CNN 디코더 (특징맵 → 실제 이미지 픽셀) |
| **클래스 조건** | 없음 (Unconditional) | 클래스 레이블 임베딩 → AdaLN 조건화 |
| **스케일 수** | 4단계 (1→2→3→4) | 10단계 (1→2→3→...→16 등) |
| **샘플링 전략** | argmax (결정적) | Top-k/Top-p 샘플링 + temperature |
| **위치 인코딩** | 없음 | 2D 위치 인코딩 (각 스케일 내) |
| **KV 캐시** | 없음 | 이전 스케일의 KV를 캐시하여 재사용 |

### 실제 VAR 전체 아키텍처 (참고용)

```
실제 이미지
    │
    ▼
┌──────────┐     ┌───────────────────────┐     ┌──────────┐
│ CNN      │     │ Multi-Scale Residual  │     │ VAR      │
│ Encoder  │────▶│ Quantizer (VQVAE-2)   │────▶│ Transformer │
│          │     │ + EMA Codebook        │     │ (GPT-2 기반) │
└──────────┘     └───────────────────────┘     └──────────┘
                                                    │
                         학습: Teacher Forcing ◀────┘
                         추론: Autoregressive  ◀────┘
                                                    │
                                                    ▼
                                            ┌──────────┐
                                            │ CNN      │
                                            │ Decoder  │────▶ 생성된 이미지
                                            └──────────┘
```

---

> **💡 팁**: 이 Mock 코드로 VAR의 핵심 알고리즘 흐름(잔차 양자화 + 스케일 단위 AR)을
> 충분히 이해한 뒤, 공식 구현체([GitHub: FoundationVision/VAR](https://github.com/FoundationVision/VAR))를
> 참고하면 실제 모델의 세부 사항도 빠르게 파악할 수 있습니다.
