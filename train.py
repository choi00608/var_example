import torch
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import os

from models.vqvae import VQVAE
from models.next_scale_ar import VARTransformer


# ──────────────────────────────────────────────
#  학습 관련 헬퍼 함수
# ──────────────────────────────────────────────

def build_next_scale_input(quantizer, token_idx: torch.Tensor, current_pn: int, next_pn: int, embed_dim: int) -> torch.Tensor:
    """
    현재 스케일의 토큰 인덱스로부터 다음 스케일의 입력 맵을 생성합니다.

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


def train_step(ar_model: VARTransformer, vqvae, inputs: torch.Tensor) -> torch.Tensor:
    """
    배치 하나에 대한 Teacher Forcing 학습 스텝을 수행합니다.

    동작 방식 (Teacher Forcing):
      - 스케일 k의 토큰을 예측할 때, 이전 스케일의 '정답' 토큰을 컨텍스트로 사용합니다.
      - 모델이 틀린 예측을 해도 다음 스케일에는 항상 정답을 입력으로 제공합니다.
      - 학습 초기의 불안정성을 줄이고 수렴을 빠르게 합니다.

    컨텍스트 누적 과정:
      루프 1: context = [SOS]                    → 1×1 스케일 로짓 예측, Loss 계산
      루프 2: context = [SOS, 1×1 정답]          → 2×2 스케일 로짓 예측, Loss 계산
      루프 3: context = [SOS, 1×1, 2×2 정답]    → 3×3 스케일 로짓 예측, Loss 계산
      ...

    Args:
        ar_model (VARTransformer): 학습 중인 VAR 트랜스포머 모델
        vqvae: 고정된(frozen) VQ-VAE 모델
        inputs (Tensor): 배치 이미지, shape (B, 3, H, W)

    Returns:
        total_loss (Tensor): 전체 스케일에 걸친 Cross-Entropy Loss 합계 (역전파 가능)
    """
    B = inputs.shape[0]
    embed_dim = ar_model.embed_dim
    patch_nums = ar_model.patch_nums

    # (A) VQ-VAE로 이미지 → 다중 스케일 정답 토큰 인덱스 추출 (Gradient 차단)
    with torch.no_grad():
        gt_idx_list = vqvae.img_to_idxBl(inputs)
    # gt_idx_list = [idx(B,1), idx(B,4), idx(B,9), idx(B,16), ...]

    # (B) SOS 토큰으로 컨텍스트 시퀀스 초기화
    context = ar_model.sos.expand(B, 1, -1)  # (B, 1, embed_dim)
    next_token_map = context  # 현재 추가된 스케일 맵 (처음엔 SOS)

    total_loss = 0.0

    # (C) 스케일별 Teacher Forcing 루프
    for si, pn in enumerate(patch_nums):
        # ① 트랜스포머 순전파: 누적 컨텍스트 → 현재 스케일 로짓
        current_scale_len = next_token_map.shape[1]
        logits = ar_model(context, current_scale_len)  # (B, P_k*P_k, vocab_size)

        # ② 정답 토큰과 비교하여 Cross-Entropy Loss 계산
        target_idx = gt_idx_list[si]  # (B, P_k*P_k)
        loss = F.cross_entropy(logits.view(-1, ar_model.vocab_size), target_idx.view(-1))
        total_loss = total_loss + loss

        # ③ Teacher Forcing: 다음 스케일 입력으로 '예측값'이 아닌 '정답'을 사용
        if si != len(patch_nums) - 1:
            next_token_map = build_next_scale_input(
                ar_model.quantizer, target_idx, pn, patch_nums[si + 1], embed_dim
            )
            # 컨텍스트 누적 (이전 스케일 정보를 보존)
            context = torch.cat([context, next_token_map], dim=1)

    return total_loss


# ──────────────────────────────────────────────
#  메인 학습 루프
# ──────────────────────────────────────────────

def main():
    # 1. Device 설정 (Apple Silicon MPS 지원)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("MPS 디바이스를 사용합니다.")
    else:
        device = torch.device("cpu")
        print("CPU 디바이스를 사용합니다.")

    # 2. 모델 초기화
    print("\n=== 1. 모델 초기화 ===")

    # 공식 VQ-VAE 로드 (가중치 파일 필요, 학습하지 않음)
    vqvae = VQVAE(vocab_size=4096, z_channels=32, ch=160, test_mode=True).to(device)
    vqvae_weight_path = "checkpoints/vae_ch160v4096z32.pth"
    if os.path.exists(vqvae_weight_path):
        vqvae.load_state_dict(torch.load(vqvae_weight_path, map_location=device))
        print(f"공식 VQVAE 가중치 로드 완료: {vqvae_weight_path}")
    else:
        raise FileNotFoundError(f"사전학습된 VQVAE 가중치를 찾을 수 없습니다: {vqvae_weight_path}")
    vqvae.eval()

    # VAR 트랜스포머 (학습 대상)
    # vq_embed_dim=32: VQ-VAE 코드북 벡터 차원
    # transformer_dim=256: 트랜스포머 내부 처리 차원 (입력 프로젝션으로 연결)
    ar_model = VARTransformer(quantizer=vqvae.quantize, vq_embed_dim=32, transformer_dim=256).to(device)
    param_count = sum(p.numel() for p in ar_model.parameters() if p.requires_grad)
    print(f"트랜스포머 파라미터 수: {param_count:,}")
    optimizer = optim.Adam(ar_model.parameters(), lr=5e-4)

    # 3. CIFAR-10 'ship' 클래스 데이터셋 로드
    print("\n=== 2. CIFAR-10 데이터셋 로드 ===")
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # [-1, 1]로 정규화
    ])
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)

    # 🚀 [밤샘 학습 모드 스위치] 🚀
    # 밤에 주무실 때 켜둘 거라면 True로 바꾸세요. (약 12~16시간 소요 예상)
    OVERNIGHT_MODE = False

    ship_indices = [i for i, target in enumerate(trainset.targets) if target == 8]
    
    if not OVERNIGHT_MODE:
        ship_indices = ship_indices[:500]  # 빠른 테스트용 500장
        epochs = 10
    else:
        # OVERNIGHT_MODE = True 일 때: 5000장 전체 사용
        epochs = 150 
        
    ship_dataset = torch.utils.data.Subset(trainset, ship_indices)
    # 메모리가 허락한다면 batch_size=4로 늘리면 속도가 조금 더 빠릅니다.
    trainloader = torch.utils.data.DataLoader(ship_dataset, batch_size=4 if OVERNIGHT_MODE else 2, shuffle=True, num_workers=0)

    # 4. 학습 루프
    print("\n=== 3. 모델 학습 (Training) ===")
    print(f"  모드: {'🌙 밤샘 학습 (전체 데이터)' if OVERNIGHT_MODE else '⚡️ 빠른 테스트 (500장)'}")
    print(f"  데이터셋 크기: {len(ship_dataset)}장 (ship 클래스)")
    print(f"  배치 크기: {trainloader.batch_size}, 에포크당 배치 수: {len(trainloader)}")
    ar_model.train()

    for epoch in range(epochs):
        epoch_loss = 0.0
        num_batches = 0

        for i, (inputs, _) in enumerate(trainloader):
            inputs = inputs.to(device)  # (B, 3, 256, 256)
            optimizer.zero_grad()

            # train_step 함수가 전체 Teacher Forcing 학습 로직을 담당
            ar_loss = train_step(ar_model, vqvae, inputs)

            ar_loss.backward()
            optimizer.step()

            epoch_loss += ar_loss.item()
            num_batches += 1

            # 100 배치마다 중간 경과 출력
            if (i + 1) % 100 == 0:
                print(f"  [Epoch {epoch+1}/{epochs}, Batch {i+1}/{len(trainloader)}] Loss: {ar_loss.item():.4f}")

        avg_loss = epoch_loss / num_batches
        print(f"[Epoch {epoch+1}/{epochs} 완료] 평균 Loss: {avg_loss:.4f}")

    print("학습 완료!")

    # 5. 가중치 저장
    print("\n=== 4. 모델 가중치 저장 ===")
    os.makedirs("checkpoints", exist_ok=True)
    checkpoint_path = "checkpoints/var_checkpoint.pth"
    torch.save({
        'ar_model_state_dict': ar_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, checkpoint_path)
    print(f"가중치가 성공적으로 저장되었습니다: {checkpoint_path}")


if __name__ == "__main__":
    main()
