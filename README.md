# VAR (Visual AutoRegressive Modeling) 구현 코드 설명서

> **논문**: *Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction* (Tian et al., 2024)

---

## 목차

1. [프로젝트 구조](#1-프로젝트-구조)
2. [VAR의 핵심 아이디어](#2-var의-핵심-아이디어)
3. [전체 파이프라인 흐름도](#3-전체-파이프라인-흐름도)
4. [모듈별 상세 설명](#4-모듈별-상세-설명)
   - [4.1 VQVAE (공식 가중치)](#41-vqvae-공식-가중치)
   - [4.2 VARTransformer](#42-vartransformer)
5. [학습 파이프라인 (train.py)](#5-학습training-파이프라인-trainpy)
6. [추론 파이프라인 (infer.py)](#6-추론inference-파이프라인-inferpy)
7. [실제 논문과의 비교 및 개선 사항](#7-실제-논문과의-비교-및-개선-사항)

---

## 1. 프로젝트 구조

```
var_implement/
├── models/
│   ├── vqvae.py               # 핵심 1: 다중 스케일 잔차 양자화기 (공식 코드)
│   ├── next_scale_ar.py       # 핵심 2: Next-Scale 자기회귀 트랜스포머
│   └── helpers.py             # 유틸리티 (Top-k/Top-p 확률적 샘플링 등)
├── train.py                   # 모델 학습 스크립트 (Teacher Forcing)
├── infer.py                   # 모델 추론 및 이미지 생성 스크립트 (Autoregressive)
├── data/                      # CIFAR-10 데이터셋 다운로드 경로
├── checkpoints/               # VQVAE 및 학습된 트랜스포머 가중치 보관소
└── output_images/             # 추론 결과 이미지 보관소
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
│  │  (VQVAE)          │    │  (AR Transformer)      │     │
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
    A["입력 이미지 (CIFAR-10)"] --> B["VQVAE.img_to_idxBl"]
    B --> C["정답 토큰 시퀀스 gt_idx_list"]
    C --> D["VARTransformer.forward"]
    D --> E["Cross Entropy Loss (스케일별 누적 합산)"]
    E --> F["loss.backward() & optimizer.step()"]

    style A fill:#4A90D9,color:#fff
    style B fill:#7B68EE,color:#fff
    style C fill:#F5A623,color:#fff
    style D fill:#7B68EE,color:#fff
    style E fill:#D0021B,color:#fff
    style F fill:#417505,color:#fff
```

### 추론 시 (Inference)

```mermaid
flowchart TD
    A["SOS 토큰"] --> B["VARTransformer 로짓 산출"]
    B --> C["Top-k / Top-p 확률적 샘플링"]
    C --> D["생성된 토큰 시퀀스 generated_idx_list"]
    D -->|다음 스케일 컨텍스트로 누적| B
    D --> E["VQVAE.idxBl_to_reconstructed_img"]
    E --> F["최종 생성 이미지"]

    style A fill:#4A90D9,color:#fff
    style B fill:#7B68EE,color:#fff
    style C fill:#F5A623,color:#fff
    style D fill:#F5A623,color:#fff
    style E fill:#7B68EE,color:#fff
    style F fill:#50E3C2,color:#333
```

---

## 4. 모듈별 상세 설명

### 4.1 VQVAE (공식 가중치)

> 📁 파일: `models/vqvae.py`
>
> 역할: 이미지를 세밀도가 다른 K개의 이산 토큰 스케일 맵으로 압축(인코딩)하고, 반대로 토큰들을 픽셀 이미지로 복원(디코딩)합니다.
본 프로젝트에서는 VAR 공식 깃허브에서 제공하는 가중치를 로드하여 특징 추출기로 사용합니다.

#### 주요 기능
- `img_to_idxBl(img)`: 연속된 이미지를 입력받아 잔차(Residual) 양자화를 거친 후, 각 스케일별 정답 토큰 인덱스(`gt_idx_list`)를 반환합니다.
- `idxBl_to_reconstructed_img(idx_list)`: 모델이 생성한 토큰 시퀀스를 입력받아 사람이 볼 수 있는 실제 이미지(픽셀)로 복원합니다.

---

### 4.2 VARTransformer

> 📁 파일: `models/next_scale_ar.py`
>
> 역할: VQVAE가 변환한 토큰들의 패턴을 학습하여, 이전 스케일 맵(1x1)을 보고 다음 스케일 맵(2x2)을 자기회귀적으로 예측합니다.

#### 클래스 계층 및 구조
- **입력 프로젝션**: VQ-VAE의 임베딩 차원(32)을 트랜스포머 처리 차원(256)으로 확장합니다.
- **위치 인코딩**: 1D 학습형 Positional Encoding을 더해 토큰의 공간적/순서적 위치 정보를 주입합니다.
- **Transformer Encoder**: 6-layer, 8-head의 PyTorch 표준 Multi-Head Self-Attention 구조입니다.
- **출력 정규화 (LayerNorm)**: Post-LN 구조에서 계층을 거치며 누적되는 분산 폭발을 막아주어 학습 초반 Loss가 우주로 날아가는 현상을 방지합니다.
- **출력 헤드**: 트랜스포머 차원(256)을 어휘 사전 크기(4096)로 변환해 로짓(Logits)을 뱉습니다.
- **SOS 토큰**: 학습된 파라미터로, 생성의 가장 첫 출발점을 알려주는 단일 토큰입니다.

---

## 5. 학습(Training) 파이프라인 (`train.py`)

학습은 **Teacher Forcing** 방식으로 진행됩니다. 모델이 다음 스케일을 예측할 때, "이전 단계에서 자신이 예측한 값"이 아닌 **"정답(Ground Truth)"**을 컨텍스트로 제공하여 안정적이고 빠른 학습을 돕습니다.

```python
# 1. 초기 컨텍스트는 SOS 토큰
context = ar_model.sos.expand(B, 1, -1)

for si, pn in enumerate(patch_nums):
    # 2. 순전파를 통해 현재 스케일 예측 로짓(Logits) 산출
    logits = ar_model(context, current_scale_len)
    
    # 3. 정답 토큰과 비교하여 Cross-Entropy Loss 계산 및 누적
    loss = F.cross_entropy(logits, target_idx)
    
    # 4. 다음 입력을 구성할 때 "모델의 예측값"이 아닌 "정답"을 임베딩하여 누적!
    next_token_map = build_next_scale_input(target_idx)
    context = torch.cat([context, next_token_map], dim=1)
```

> **💡 OVERNIGHT_MODE**: `train.py` 내부에 `OVERNIGHT_MODE` 플래그가 있습니다. 빠른 테스트 시에는 `False`(500장, 10에포크)로 두며, 취침 전 장기간 학습 시 `True`(5000장 전체, 150에포크)로 설정하여 그럴싸한 형태의 이미지를 얻을 수 있습니다.

---

## 6. 추론(Inference) 파이프라인 (`infer.py`)

추론은 **Autoregressive (자기회귀)** 방식으로 진행됩니다. 한 번 정답 없이 생성의 세계에 내던져진 모델은 "자신이 방금 예측한 값"을 바탕으로 다음 스케일을 상상해 냅니다.

```python
context = ar_model.sos.expand(B, 1, -1)

for si, pn in enumerate(patch_nums):
    # 1. 순전파를 통해 다음 스케일 로짓(Logits) 산출
    logits = ar_model(context, current_scale_len)
    
    # 2. 로짓을 확률분포로 바꾸어 무작위성(다양성)을 섞은 토큰 샘플링 (Top-k, Top-p)
    predicted_idx = sample_with_top_k_top_p_(logits, top_k=50, top_p=0.95)
    
    # 3. 다음 입력을 구성할 때 "자신의 예측값"을 그대로 사용!
    next_token_map = build_next_scale_input(predicted_idx)
    context = torch.cat([context, next_token_map], dim=1)
```

> **왜 argmax가 아닌 Top-k/Top-p 샘플링인가요?**
> argmax를 쓰면 로짓이 아주 미세하게 높은 단일 토큰만 계속 반복 생성하여 똑같은 패턴의 하얀 백지나 블록이 만들어집니다. 확률적 샘플링을 적용하면 생성되는 이미지마다 고유한 텍스처(구름, 파도 패턴 등)와 다양성을 보장할 수 있습니다.

---

## 7. 실제 논문과의 비교 및 개선 사항

초기 구현체는 흐름 파악을 위한 뼈대(Mock) 였으나, 현재 코드는 **실제 작동하는 축소판 VAR 모델**로 진화했습니다.

| 요소 | 초기 뼈대 코드 | 현재 구현 코드 (개선됨) | 실제 VAR 논문 |
|----------|--------------|-----------------------|-------------|
| **트랜스포머** | `nn.Linear` 1장 | **6 Layer, 8 Head 트랜스포머 (256차원)** | Multi-Head Self-Attention + AdaLN (수십 레이어) |
| **정규화** | 없음 | **LayerNorm 추가 (Loss 폭발/수렴 문제 해결)** | AdaLN |
| **샘플링 전략** | argmax (무조건 최대값) | **Top-k (50) + Top-p (0.95) 확률적 샘플링** | Top-k/Top-p 샘플링 + temperature |
| **위치 인코딩** | 없음 | **1D Positional Encoding 학습** | 2D 위치 인코딩 |
| **학습 데이터** | 랜덤 텐서 | **CIFAR-10 'Ship' 클래스 실제 이미지** | ImageNet 1.3M |
| **생성 조건** | 없음 | 없음 (Ship 클래스 하나만 생성하므로 SOS 공유) | 클래스 레이블 임베딩 조건화 |
| **코드 분리** | 모듈 한 곳에 뒤섞임 | **`train.py` / `infer.py` 역할 분리로 명확화** | 분산 학습 스크립트 |

본 리포지토리는 엄청난 컴퓨팅 파워가 요구되는 대규모 생성형 트랜스포머 모델의 본질을 **개인 맥북 환경에서도 직접 학습해보고 구동 원리를 100% 이해할 수 있도록** 정밀하게 튜닝된 교육용·연구용 구현체입니다.
