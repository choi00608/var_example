import torch
import torch.nn as nn
import torch.nn.functional as F


class VARTransformer(nn.Module):
    """
    VAR 논문의 핵심 2: 스케일 단위(Next-Scale) 자기회귀 생성기

    ※ 이 클래스는 모델 구조(레이어 정의)와 순수 순전파(입력 → 로짓 출력)만 담당합니다.
       학습(Teacher Forcing) 로직은 train.py의 train_step() 함수에,
       추론(Autoregressive Generation) 로직은 infer.py의 generate_images() 함수에 있습니다.

    아키텍처:
      VQ-VAE 임베딩(32차원) → 입력 프로젝션(32→256) → 트랜스포머(256차원, 6레이어) → 출력 헤드(256→4096)
    """
    def __init__(self, quantizer, vq_embed_dim=32, transformer_dim=256):
        """
        Args:
            quantizer: VQ-VAE의 양자화기 (코드북 임베딩 테이블 보유)
            vq_embed_dim (int): VQ-VAE 임베딩 차원 (코드북 벡터 크기, 기본 32)
            transformer_dim (int): 트랜스포머 내부 처리 차원 (기본 256)
        """
        super().__init__()
        self.quantizer = quantizer
        self.patch_nums = getattr(quantizer, 'v_patch_nums', getattr(quantizer, 'patch_nums', (1, 2, 3, 4)))
        self.vq_embed_dim = vq_embed_dim
        self.transformer_dim = transformer_dim
        self.embed_dim = vq_embed_dim  # 외부(train/infer)에서 VQ-VAE 차원 참조용

        # --- 입력 프로젝션: VQ-VAE 차원 → 트랜스포머 차원 ---
        self.input_proj = nn.Linear(vq_embed_dim, transformer_dim)

        # --- 트랜스포머 블록 (Self-Attention 기반, 6레이어) ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=8,
            dim_feedforward=1024,
            batch_first=True,
            dropout=0.1
        )
        self.transformer_block = nn.TransformerEncoder(encoder_layer, num_layers=6)

        # --- 위치 인코딩 (트랜스포머 차원, 모든 스케일 토큰 합 + SOS) ---
        total_seq_len = sum(pn * pn for pn in self.patch_nums) + 1  # +1 for SOS
        self.pos_emb = nn.Parameter(torch.randn(1, total_seq_len, transformer_dim) * 0.02)

        # --- 최종 정규화 및 어휘 사전 출력 헤드 ---
        self.vocab_size = getattr(quantizer, 'vocab_size', 4096)
        self.ln_f = nn.LayerNorm(transformer_dim)
        self.output_head = nn.Linear(transformer_dim, self.vocab_size)
        
        # 가중치 초기화 최적화 (출력 헤드 분산 줄이기)
        nn.init.normal_(self.output_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.output_head.bias)

        # --- SOS (Start of Sequence) 토큰: VQ-VAE 차원 (프로젝션 전 입력) ---
        self.sos = nn.Parameter(torch.randn(1, 1, vq_embed_dim))

    def forward(self, context: torch.Tensor, current_scale_len: int) -> torch.Tensor:
        """
        누적된 컨텍스트 시퀀스를 트랜스포머에 통과시키고,
        가장 최근에 추가된 스케일의 토큰에 대한 로짓(logits)을 반환합니다.

        Args:
            context (Tensor): 누적된 입력 시퀀스, shape (B, seq_len, vq_embed_dim=32)
            current_scale_len (int): 가장 최근에 추가된 스케일의 토큰 수

        Returns:
            logits (Tensor): 최신 스케일에 대한 예측 점수, shape (B, current_scale_len, vocab_size)
        """
        seq_len = context.shape[1]

        # 1. 입력 프로젝션: VQ-VAE 차원(32) → 트랜스포머 차원(256)
        x = self.input_proj(context)

        # 2. 위치 인코딩 적용
        x = x + self.pos_emb[:, :seq_len, :]

        # 3. 트랜스포머에 전체 누적 컨텍스트 통과
        x = self.transformer_block(x)

        # 4. 최신 스케일에 해당하는 출력 부분만 슬라이싱
        x_current_scale = x[:, -current_scale_len:, :]
        
        # 5. 최종 LayerNorm 적용 (중요: Post-LN 트랜스포머의 누적 분산 방지)
        x_current_scale = self.ln_f(x_current_scale)

        # 6. 로짓 출력
        logits = self.output_head(x_current_scale)  # (B, current_scale_len, vocab_size)

        return logits
