# 기준 덤프 형식

원본 PyTorch 모델의 중간 값을 저장한 것을 덤프라고 부릅니다. 덤프는 각자 자기 환경에서 원본을 돌려 만들고, 아래 형식만 지키면 서로 비교하거나 vAi 구현과 비교할 수 있습니다.

## 덤프 만들기

1. 원본 코드: [OpenHelix-Team/VLA-Adapter](https://github.com/OpenHelix-Team/VLA-Adapter), 커밋 `23fa0c9`
2. 가중치: [VLA-Adapter/LIBERO-Spatial-Pro](https://huggingface.co/VLA-Adapter/LIBERO-Spatial-Pro)
3. 입력: [fixed-input.json](../experimental/vlaadapter/fixed-input.json)의 이미지 2장, 지시문, 상태
4. 원본의 평가 함수 `get_vla_action()`으로 FP32로 돌리면서, 아래 표의 값을 저장합니다.

원본은 BF16으로 돌게 되어 있으니 FP32로 바꿔야 합니다. NVIDIA에서는 TF32도 꺼야 FP32 정밀도가 나옵니다.

## 저장 형식

한 번 실행한 결과를 폴더 하나에, **아래 이름의 파일 3개**로 저장합니다.

```text
data/ckpts/vlaadapter/golden-nvidia/
├── vision.safetensors
├── llm.safetensors
└── policy.safetensors
```

- 파일마다 아래 표의 값만 넣습니다. 값 이름도 표와 똑같이 씁니다.
- **모든 값은 F32**로 저장합니다. 토큰 ID와 마스크도 마찬가지입니다. vAi가 정수 형식을 읽지 못합니다.
- 형상은 표와 같게 저장합니다. 배치 축 1도 그대로 둡니다.
- 덤프는 커밋하지 않습니다. 한 벌이 약 120MB입니다.

### vision.safetensors

| 값 이름 | 형상 | 내용 |
|---|---|---|
| `input.pixel_values` | [1, 12, 224, 224] | 전처리를 마친 이미지 |
| `vision.dino` | [1, 512, 1024] | DINOv2 출력 |
| `vision.siglip` | [1, 512, 1152] | SigLIP 출력 |
| `vision.projected` | [1, 512, 896] | 프로젝터 출력 |

### llm.safetensors

| 값 이름 | 형상 | 내용 |
|---|---|---|
| `input.input_ids` | [1, 56] | 프롬프트 토큰 ID |
| `llm.inputs_embeds` | [1, 633, 896] | LLM 입력 |
| `llm.attention_mask` | [1, 633] | LLM 마스크 |
| `llm.hidden.00` ~ `llm.hidden.24` | [1, 633, 896] | LLM `hidden_states` 25개 |

### policy.safetensors

| 값 이름 | 형상 | 내용 |
|---|---|---|
| `input.proprio` | [8] | 정규화 전 상태 |
| `input.proprio_norm` | [8] | 정규화 후 상태 |
| `policy.input` | [1, 25, 576, 896] | 정책망 입력 |
| `policy.block.00` ~ `policy.block.23` | [1, 8, 896] | 정책망 블록별 출력 |
| `action.normalized` | [1, 8, 7] | 정책망 출력 |
| `action.final` | [8, 7] | 최종 행동 (그리퍼 후처리 전) |

카메라가 둘인 값은 agentview, wrist 순서입니다. 비전 출력은 카메라마다 256토큰을 이어 붙여 512토큰이 됩니다.

## 형식 검사와 비교

[compare-dumps.py](../experimental/vlaadapter/compare-dumps.py)로 형식이 맞는지 확인하고 두 덤프를 비교합니다. `numpy`와 `safetensors`만 있으면 됩니다.

```bash
python models/experimental/vlaadapter/compare-dumps.py data/ckpts/vlaadapter/golden-nvidia
python models/experimental/vlaadapter/compare-dumps.py data/ckpts/vlaadapter/golden data/ckpts/vlaadapter/golden-nvidia
```

- 폴더 하나만 주면 형식만 검사합니다. 파일 이름, 파일마다 들어갈 값, F32, 형상이 표와 같은지 확인합니다.
- 폴더 두 개를 주면 둘 다 검사한 뒤 같은 이름끼리 비교합니다. cosine 0.9999 이상이면 통과이고, 토큰 ID는 완전히 같아야 통과입니다.

vAi 구현과의 비교는 C++의 [compare.h](../experimental/vlaadapter/compare.h)가 같은 값 이름으로 덤프를 읽어서 합니다.

## 지금 있는 덤프

| 폴더 | 장비 | 비고 |
|---|---|---|
| `golden` | CPU (torch 2.2) | vAi와 비교할 기준 |
| `golden-amd` | RX 9070 XT (WSL2, ROCm, torch 2.9) | `golden`과 61개 모두 통과. 최종 행동 오차 0.0000008 |
| `golden-nvidia` | RTX 3070 (Windows, CUDA 12.1, torch 2.2) | `golden`과 61개 모두 통과. 최종 행동 오차 0.0000008. [dump-golden.py](../experimental/vlaadapter/dump-golden.py)로 만듦 |

세 덤프 모두 [Release `vlaadapter-golden-v1`](https://github.com/zzenn-lee/vAi/releases/tag/vlaadapter-golden-v1)에서 받아 `data/ckpts/vlaadapter/`에 풀면 됩니다. 세 덤프끼리 비교한 결과는 [B1-compare.md](B1-compare.md)에 있습니다.
