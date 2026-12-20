# 기준 덤프 비교

같은 입력([fixed-input.json](../experimental/vlaadapter/fixed-input.json))으로 원본 PyTorch를 FP32로 돌린 덤프 세 벌을 서로 비교한 결과입니다. 덤프 형식은 [B1-dump.md](B1-dump.md)에 있습니다.

## 덤프

| 폴더 | 장비 | torch | 만든 사람 | 받는 곳 |
|---|---|---|---|---|
| `golden` | CPU | 2.2.0 | 채은 | Release `vlaadapter-golden.zip` |
| `golden-amd` | AMD RX 9070 XT (WSL2, ROCm 7.2.4) | 2.9.1 | 채은 | Release `vlaadapter-golden-amd.zip` |
| `golden-nvidia` | NVIDIA RTX 3070 (Windows, CUDA 12.1, TF32 끔) | 2.2.0 | 동인 | Release `vlaadapter-golden-nvidia.zip` |

세 덤프는 [Release `vlaadapter-golden-v1`](https://github.com/zzenn-lee/vAi/releases/tag/vlaadapter-golden-v1)에 있습니다. `golden-nvidia`는 [dump-golden.py](../experimental/vlaadapter/dump-golden.py)로 만들었습니다.

## 결과

**세 쌍 모두 61개 값이 통과합니다.** 가장 낮은 cosine이 0.99999999995이고, 최종 행동의 차이는 0.0000013 이하입니다. 장비가 달라도 기준값은 사실상 같으니, vAi 구현은 어느 덤프와 비교해도 됩니다.

아래 숫자는 최대 절대 오차입니다. 여러 값을 묶은 줄은 그중 가장 큰 값입니다.

| 단계 | 값 이름 | golden ↔ amd | golden ↔ nvidia | amd ↔ nvidia |
|---|---|---|---|---|
| 이미지 전처리 | `input.pixel_values` | 0 | 0 | 0 |
| DINOv2 | `vision.dino` | 1.1e-03 | 7.3e-04 | 6.6e-04 |
| SigLIP | `vision.siglip` | 7.2e-04 | 5.5e-04 | 6.2e-04 |
| 프로젝터 | `vision.projected` | 7.2e-05 | 4.5e-05 | 8.2e-05 |
| 토큰 ID | `input.input_ids` | 0 | 0 | 0 |
| LLM 입력 | `llm.inputs_embeds` | 7.2e-05 | 4.5e-05 | 8.2e-05 |
| LLM hidden 25개 | `llm.hidden.00 ~ 24` | 2.6e-03 | 1.6e-03 | 2.2e-03 |
| 상태 정규화 | `input.proprio_norm` | 0 | 0 | 0 |
| 정책망 입력 | `policy.input` | 2.6e-03 | 1.6e-03 | 2.2e-03 |
| 정책망 블록 24개 | `policy.block.00 ~ 23` | 2.6e-05 | 1.7e-05 | 2.1e-05 |
| 정책망 출력 | `action.normalized` | 1.0e-06 | 1.3e-06 | 2.3e-06 |
| 최종 행동 | `action.final` | 7.7e-07 | 7.8e-07 | 1.3e-06 |

- 이미지 전처리, 토큰 ID, 상태 정규화는 세 덤프가 비트 단위로 같습니다. 전처리(TensorFlow의 JPEG, lanczos3, crop)가 장비마다 다르게 나올 걱정은 없습니다.
- LLM hidden의 오차 0.001~0.003은 값이 1000을 넘는 두 토큰(0번, 597번)에서 나옵니다. 상대 오차로는 1e-6 수준입니다.
- 정책망을 지나면 오차가 다시 작아져 최종 행동은 1e-6 수준입니다.

### vAi 구현과의 차이 (참고)

vAi의 LLM(A4, [llm.h](../experimental/vlaadapter/llm.h))은 RTX 3070에서 `golden`과 비교해 hidden 24개의 최소 cosine이 0.999989, 최대 절대 오차가 약 3입니다(상대 오차 6e-3). 장비 간 차이(최대 0.003)보다 1000배 크고, NVIDIA의 vAi 행렬 곱 커널이 FP32 값을 FP16으로 반올림해 읽기 때문입니다. 장비 간 차이는 vAi 오차를 판단할 때 무시해도 되는 크기입니다.

## 덤프를 만들 때 맞춰야 하는 것

정책망 RoPE의 주파수(`inv_freq`)는 체크포인트에 없고 코드가 FP32로 계산합니다. 원본은 정책망을 `.to(torch.bfloat16)`으로 바꾸면서 이 값도 BF16으로 반올림합니다. 세 덤프 모두 **BF16으로 반올림한 값**을 FP32로 씁니다.

반올림하지 않은 FP32 주파수로 돌리면 `golden`과 54개만 통과합니다. 정책망 블록이 최대 0.35, 최종 행동이 0.006 어긋납니다. vAi의 Pro RoPE 노드(B4)도 반올림한 주파수를 써야 기준 덤프와 맞습니다.

## 다시 비교하기

```bash
python models/experimental/vlaadapter/compare-dumps.py data/ckpts/vlaadapter/golden data/ckpts/vlaadapter/golden-nvidia
```

<details>
<summary>값별 최대 절대 오차 (61개)</summary>

| 값 이름 | golden ↔ amd | golden ↔ nvidia | amd ↔ nvidia |
|---|---|---|---|
| `input.pixel_values` | 0 | 0 | 0 |
| `vision.dino` | 1.1e-03 | 7.3e-04 | 6.6e-04 |
| `vision.siglip` | 7.2e-04 | 5.5e-04 | 6.2e-04 |
| `vision.projected` | 7.2e-05 | 4.5e-05 | 8.2e-05 |
| `input.input_ids` | 0 | 0 | 0 |
| `llm.inputs_embeds` | 7.2e-05 | 4.5e-05 | 8.2e-05 |
| `llm.attention_mask` | 0 | 0 | 0 |
| `llm.hidden.00` | 7.2e-05 | 4.5e-05 | 8.2e-05 |
| `llm.hidden.01` | 8.7e-05 | 4.7e-05 | 8.8e-05 |
| `llm.hidden.02` | 9.5e-05 | 6.5e-05 | 1.0e-04 |
| `llm.hidden.03` | 7.6e-04 | 1.2e-04 | 8.9e-04 |
| `llm.hidden.04` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.05` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.06` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.07` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.08` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.09` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.10` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.11` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.12` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.13` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.14` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.15` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.16` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.17` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.18` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.19` | 2.6e-03 | 3.9e-04 | 2.2e-03 |
| `llm.hidden.20` | 2.6e-03 | 4.2e-04 | 2.2e-03 |
| `llm.hidden.21` | 2.6e-03 | 3.7e-04 | 2.2e-03 |
| `llm.hidden.22` | 1.6e-03 | 7.9e-04 | 7.9e-04 |
| `llm.hidden.23` | 1.6e-03 | 7.9e-04 | 7.9e-04 |
| `llm.hidden.24` | 7.6e-04 | 1.6e-03 | 1.8e-03 |
| `input.proprio` | 0 | 0 | 0 |
| `input.proprio_norm` | 0 | 0 | 0 |
| `policy.input` | 2.6e-03 | 1.6e-03 | 2.2e-03 |
| `policy.block.00` | 3.9e-06 | 2.3e-06 | 3.6e-06 |
| `policy.block.01` | 3.4e-06 | 2.5e-06 | 2.7e-06 |
| `policy.block.02` | 3.0e-06 | 1.7e-06 | 2.9e-06 |
| `policy.block.03` | 8.3e-06 | 3.2e-06 | 7.6e-06 |
| `policy.block.04` | 8.3e-06 | 7.3e-06 | 1.0e-05 |
| `policy.block.05` | 9.1e-06 | 7.5e-06 | 8.6e-06 |
| `policy.block.06` | 2.6e-05 | 1.3e-05 | 1.4e-05 |
| `policy.block.07` | 7.4e-06 | 4.8e-06 | 1.0e-05 |
| `policy.block.08` | 1.4e-05 | 1.0e-05 | 1.1e-05 |
| `policy.block.09` | 9.1e-06 | 9.4e-06 | 1.1e-05 |
| `policy.block.10` | 7.0e-06 | 1.7e-05 | 2.1e-05 |
| `policy.block.11` | 4.3e-06 | 5.0e-06 | 8.0e-06 |
| `policy.block.12` | 3.9e-06 | 5.1e-06 | 6.9e-06 |
| `policy.block.13` | 5.0e-06 | 2.5e-06 | 6.0e-06 |
| `policy.block.14` | 4.8e-06 | 2.9e-06 | 5.4e-06 |
| `policy.block.15` | 4.5e-06 | 3.2e-06 | 4.1e-06 |
| `policy.block.16` | 5.5e-06 | 1.9e-06 | 5.8e-06 |
| `policy.block.17` | 3.8e-06 | 1.5e-06 | 4.5e-06 |
| `policy.block.18` | 4.1e-06 | 1.9e-06 | 4.1e-06 |
| `policy.block.19` | 1.0e-05 | 2.9e-06 | 1.1e-05 |
| `policy.block.20` | 9.5e-06 | 2.4e-06 | 9.5e-06 |
| `policy.block.21` | 5.7e-06 | 1.9e-06 | 5.2e-06 |
| `policy.block.22` | 4.8e-06 | 1.0e-05 | 1.1e-05 |
| `policy.block.23` | 1.1e-05 | 3.3e-06 | 1.1e-05 |
| `action.normalized` | 1.0e-06 | 1.3e-06 | 2.3e-06 |
| `action.final` | 7.7e-07 | 7.8e-07 | 1.3e-06 |

</details>
