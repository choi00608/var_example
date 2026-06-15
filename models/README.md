# VAR (Visual Autoregressive) 프로젝트 계층 구조 및 실행 가이드

이 문서는 VAR 모델 구현체의 디렉토리 구조와 각 모듈의 역할, 그리고 전체 시스템을 실행하는 방법을 설명합니다.

---

## 1. 코드 계층 구조 (Directory Structure)

VAR 프로젝트는 가독성과 유지보수를 위해 핵심 모델들을 `models` 폴더로 분리하여 관리합니다.

```text
var_implement/
│
├── models/                     # VAR 모델 핵심 구성 요소
│   ├── __init__.py
│   ├── vqvae.py, quant.py 등     # [공식 모델] FoundationVision 사전학습 VQ-VAE (가중치 고정)
│   ├── next_scale_ar.py        # [학습 대상] Next-Scale 자기회귀 트랜스포머 (AR Transformer)
│   ├── dist.py                 # [공식 모델] 분산 처리 유틸리티
│   └── README.md               # 현재 문서 (구조 및 실행 방법)
│
├── train.py                    # [실행] 모델 학습 및 가중치 저장(체크포인트) 스크립트
├── infer.py                    # [실행] 저장된 가중치를 불러와 이미지 생성/추론 스크립트
│
├── checkpoints/                # (실행 시 자동 생성) 사전학습된 VQ-VAE 가중치 및 학습된 트랜스포머 가중치(*.pth) 저장소
├── data/                       # (실행 시 자동 생성) CIFAR-10 데이터셋 저장소
├── output_images/              # (실행 시 자동 생성) 추론 결과 이미지 저장소
└── .venv_implement/            # Python 가상환경
```

### 각 모듈(models 폴더 내부) 역할 요약
*   **`vqvae.py`, `quant.py` 등 (공식 사전학습 모델)**
    *   원저자가 제공하는 VQ-VAE 아키텍처 및 다중 스케일 양자화기(Multi-Scale Residual Quantizer)입니다. 실제 이미지(256x256)를 K개의 스케일로 된 이산 토큰으로 압축하고 다시 고화질 이미지로 복원합니다. 본 프로젝트에서는 가중치를 고정(`eval()`)하여 사용합니다.
*   **`next_scale_ar.py` (`VARTransformer`)**
    *   이전 스케일의 정보를 받아 병렬로 다음 스케일 전체를 한꺼번에 생성(예측)하는 트랜스포머 블록입니다. 유일하게 훈련이 진행되는 메인 모델입니다.

---

## 2. 실행 방법 (Execution Guide)

학습(Train)과 추론(Inference) 단계가 분리되어 있습니다. 먼저 학습 스크립트를 실행하여 가중치를 저장해야 합니다.

### 2.1 가상 환경 진입 및 라이브러리 확인
터미널에서 가상환경의 파이썬을 이용해 스크립트를 직접 실행할 수 있습니다. (Apple Silicon MPS 가속 지원)

### 2.2 모델 학습 (Train)
```bash
./.venv_implement/bin/python train.py
```
*   **작동 흐름**: CIFAR-10 데이터셋을 다운로드(최초 1회)하고 모델 학습을 진행합니다.
*   **결과물**: 학습이 끝나면 `checkpoints/var_checkpoint.pth` 경로에 4개 모듈(Encoder, Decoder, Quantizer, AR Model)의 최신 가중치가 통합 저장됩니다.

### 2.3 이미지 추론 및 생성 (Inference)
```bash
./.venv_implement/bin/python infer.py
```
*   **작동 흐름**: 앞서 저장한 `var_checkpoint.pth` 가중치를 불러옵니다.
*   **결과물**: 아무 조건 없이 트랜스포머가 토큰을 생성하고 이미지로 복원한 뒤 `output_images/generated_cifar10_infer.png`로 저장합니다. 원본의 복원 품질을 확인하기 위해 `reconstructed_cifar10_infer.png`도 함께 저장합니다.

---
> **💡 참고**: 현재는 모델과 데이터 배치가 매우 작게 설정되어 있어 빠른 파이프라인 검증이 가능합니다. 실제 고품질 이미지를 생성하려면 파라미터를 키우고 더 긴 에포크(Epoch)로 학습을 진행해야 합니다.
