import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import save_image
import os

from models.vqvae import VQVAE
from models.next_scale_ar import VARTransformer
from models.helpers import sample_with_top_k_top_p_


# ──────────────────────────────────────────────
#  추론 관련 헬퍼 함수
# ──────────────────────────────────────────────

def build_next_scale_input(quantizer, token_idx: torch.Tensor, current_pn: int, next_pn: int, embed_dim: int) -> torch.Tensor:
    """
    현재 스케일의 토큰 인덱스로부터 다음 스케일의 입력 맵을 생성합니다.
    (train.py의 동일 함수와 같은 로직이며, 추론 시에는 '정답' 대신 '예측값'을 입력으로 사용)

    과정:
      1. 이산 토큰 인덱스 → 연속 임베딩 벡터 (코드북 조회)
      2. 1D 시퀀스 → 2D 공간 맵 (current_pn × current_pn)
      3. 2D 맵을 다음 스케일 크기(next_pn × next_pn)로 업샘플링
      4. 다시 1D 시퀀스로 평탄화

    Args:
        quantizer: VQ-VAE의 양자화기 (임베딩 테이블 보유)
        token_idx (Tensor): 현재 스케일의 토큰 인덱스, shape (B, current_pn * current_pn)
        current_pn (int): 현재 스케일의 한 축 크기
        next_pn (int): 다음 스케일의 한 축 크기
        embed_dim (int): 임베딩 차원

    Returns:
        next_token_map (Tensor): 다음 스케일 입력, shape (B, next_pn * next_pn, embed_dim)
    """
    B = token_idx.shape[0]

    # 코드북에서 임베딩 벡터 조회: (B, P_k * P_k, embed_dim)
    h = quantizer.embedding(token_idx)

    # 1D → 2D 공간 맵: (B, embed_dim, current_pn, current_pn)
    h_spatial = h.transpose(1, 2).view(B, embed_dim, current_pn, current_pn)

    # 다음 스케일 크기로 Bicubic 업샘플링
    h_up = F.interpolate(h_spatial, size=(next_pn, next_pn), mode='bicubic', align_corners=False)

    # 2D → 1D 평탄화: (B, next_pn * next_pn, embed_dim)
    next_token_map = h_up.view(B, embed_dim, -1).transpose(1, 2)

    return next_token_map


def generate_images(ar_model: VARTransformer, vqvae, B: int) -> torch.Tensor:
    """
    학습된 VAR 트랜스포머로 이미지를 자기회귀적으로 생성합니다.

    동작 방식 (Autoregressive Generation):
      - 정답 없이 SOS 토큰에서 시작하여 스스로 토큰을 예측합니다.
      - 이전 스케일에서 '자신이 예측한 토큰'을 다음 스케일의 컨텍스트로 누적합니다.
      - 이 점이 train_step의 Teacher Forcing과의 핵심 차이입니다.

    컨텍스트 누적 과정:
      루프 1: context = [SOS]                        → 1×1 스케일 토큰 예측
      루프 2: context = [SOS, 1×1 예측]              → 2×2 스케일 토큰 예측
      루프 3: context = [SOS, 1×1, 2×2 예측]        → 3×3 스케일 토큰 예측
      ...

    Args:
        ar_model (VARTransformer): 학습된 VAR 트랜스포머 모델
        vqvae: VQ-VAE 모델 (생성된 토큰 → 픽셀 이미지 변환용)
        B (int): 생성할 이미지 수 (배치 크기)

    Returns:
        generated_images (Tensor): 생성된 이미지, shape (B, 3, H, W), 값 범위 [0, 1]
    """
    embed_dim = ar_model.embed_dim
    patch_nums = ar_model.patch_nums

    # SOS 토큰으로 컨텍스트 시퀀스 초기화
    context = ar_model.sos.expand(B, 1, -1)  # (B, 1, embed_dim)
    next_token_map = context

    generated_idx_list = []

    # 스케일별 자기회귀 생성 루프
    for si, pn in enumerate(patch_nums):
        # ① 트랜스포머 순전파: 누적 컨텍스트 → 현재 스케일 로짓
        current_scale_len = next_token_map.shape[1]
        logits = ar_model(context, current_scale_len)  # (B, P_k*P_k, vocab_size)

        # ② 로짓 → 확률적 토큰 샘플링 (Top-k / Top-p 기반)
        # argmax 대신 샘플링을 사용하여 생성되는 이미지의 다양성을 확보합니다.
        predicted_idx = sample_with_top_k_top_p_(logits, top_k=50, top_p=0.95, num_samples=1).squeeze(-1)  # (B, P_k*P_k)
        generated_idx_list.append(predicted_idx)

        # ③ Autoregressive: 다음 스케일 입력으로 '정답' 대신 '자신의 예측값' 사용
        if si != len(patch_nums) - 1:
            next_token_map = build_next_scale_input(
                ar_model.quantizer, predicted_idx, pn, patch_nums[si + 1], embed_dim
            )
            # 컨텍스트 누적 (이전 스케일 예측 정보를 보존)
            context = torch.cat([context, next_token_map], dim=1)

    # 생성된 다중 스케일 토큰 인덱스 → 픽셀 이미지로 변환 (VQ-VAE 디코더 사용)
    generated_images = vqvae.idxBl_to_img(generated_idx_list, same_shape=True, last_one=True)
    generated_images = (generated_images * 0.5) + 0.5  # [-1, 1] → [0, 1]

    return generated_images


# ──────────────────────────────────────────────
#  메인 추론 루프
# ──────────────────────────────────────────────

def main():
    # 1. Device 설정
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"사용 중인 디바이스: {device}")

    # 2. 모델 초기화
    print("\n=== 1. 모델 초기화 및 가중치 로드 ===")
    vqvae = VQVAE(vocab_size=4096, z_channels=32, ch=160, test_mode=True).to(device)
    vqvae_weight_path = "checkpoints/vae_ch160v4096z32.pth"
    if os.path.exists(vqvae_weight_path):
        vqvae.load_state_dict(torch.load(vqvae_weight_path, map_location=device))
    else:
        raise FileNotFoundError(f"사전학습된 VQVAE 가중치를 찾을 수 없습니다: {vqvae_weight_path}")

    ar_model = VARTransformer(quantizer=vqvae.quantize, vq_embed_dim=32, transformer_dim=256).to(device)

    # 3. 학습된 체크포인트 로드
    checkpoint_path = "checkpoints/var_checkpoint.pth"
    if not os.path.exists(checkpoint_path):
        print(f"경고: AR 트랜스포머 체크포인트 파일이 없습니다 ({checkpoint_path})")
        print("초기화된 가중치로 진행합니다.")
    else:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        ar_model.load_state_dict(checkpoint['ar_model_state_dict'])
        print("트랜스포머 가중치 로드 완료!")

    vqvae.eval()
    ar_model.eval()

    # 4. 추론 실행
    print("\n=== 2. 모델 추론 (Inference) 및 이미지 저장 ===")
    os.makedirs("output_images", exist_ok=True)

    with torch.no_grad():
        # (A) 새 이미지 생성 (Unconditional Generation)
        # generate_images 함수가 자기회귀 생성 로직 전체를 담당
        generated_images = generate_images(ar_model, vqvae, B=4)

        gen_save_path = "output_images/generated_cifar10_infer.png"
        save_image(generated_images, gen_save_path, nrow=2)
        print(f"새로 생성된 이미지가 저장되었습니다: {gen_save_path}")

        # (B) 원본 이미지 복원 테스트 (VQ-VAE 성능 확인용)
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=False, transform=transform)

        # 'ship' 클래스(인덱스 8) 이미지 중 첫 4장 선택
        ship_indices = [i for i, target in enumerate(trainset.targets) if target == 8]
        sample_inputs = torch.stack([trainset[ship_indices[i]][0] for i in range(4)]).to(device)

        # VQ-VAE로 원본 이미지 복원 (인코딩 → 양자화 → 디코딩)
        sample_recon = vqvae.img_to_reconstructed_img(sample_inputs, last_one=True)
        sample_recon = (sample_recon * 0.5) + 0.5

        recon_save_path = "output_images/reconstructed_cifar10_infer.png"
        save_image(sample_recon, recon_save_path, nrow=2)
        print(f"원본 복원(재구성) 이미지가 저장되었습니다: {recon_save_path}")


if __name__ == "__main__":
    main()
