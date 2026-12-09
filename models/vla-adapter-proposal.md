# 모델 후보: VLA-Adapter

## 1. 모델명 및 원본 링크

- VLA-Adapter Pro (OpenHelix-Team), MIT
- 모델: https://huggingface.co/VLA-Adapter/LIBERO-Spatial-Pro
- 전체 체크포인트: https://huggingface.co/VLA-Adapter
- VLM: https://huggingface.co/Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b
- 코드: https://github.com/OpenHelix-Team/VLA-Adapter

## 2. 모델 크기 및 입력 조건

- 크기: VLM 약 1B(BF16) + 정책 망 207MB
- 구성: DINOv2-L + SigLIP 비전(224px, 이미지당 256 패치), Qwen2.5-0.5B(24층, hidden 896), Bridge Attention 정책 24블록
- 실행 방식: VLM 순전파 1회 + 정책 망 1회. 토큰을 하나씩 생성하지 않음

| 구분 | 형태 |
|---|---|
| 입력 이미지 | 2장(3인칭, 손목), 224×224 RGB |
| 입력 텍스트 | 지시문 |
| 입력 로봇 상태 | 8차원 |
| 출력 | 행동 8스텝 × 7차원(위치 3, 회전 3, 그리퍼 1). q01/q99 통계로 역정규화 |

## 3. 재사용 가능한 노드 + 추가 구현이 필요한 연산

### 재사용

- 노드: PatchEmbedding, Linear(bias), LayerNorm, RMSNorm, Attention / MultiHeadAttention, RoPE, Activation(GELU, ReLU), GatedMul(SwiGLU), Concat, Slice, IndexCopy
- 구조: SigLIP 비전(PaliGemma), Llama 계열 디코더(Llama3)

### 추가 구현

| 종류 | 내용 |
|---|---|
| GPU 노드 | Pro 정책 망의 RoPE 변형 1개. 짝수·홀수 원소를 짝으로 묶고, 두 원소가 다른 주파수로 회전 |
| 로드 시 처리 | DINOv2 LayerScale과 정책 망 게이트(tanh(g))를 앞 Linear 가중치에 곱해 둠 |
| 그래프 구성 | 24층 hidden state에서 이미지 패치와 액션 쿼리 64개 위치 추출, 학습된 액션 쿼리 임베딩 삽입 |
| CPU | 이미지 전처리(DINOv2, SigLIP 정규화 각각), Qwen2.5 토크나이저, 행동 역정규화 |

## 4. 원본 모델과의 결과 비교 방법

- 고정 입력(LIBERO 이미지 2장, 지시문, 로봇 상태)으로 PyTorch 원본을 실행해 중간·최종 텐서를 저장
- 비교 지점: 비전 특징, LLM 층별 hidden state, 정규화된 행동(8×7), 역정규화된 최종 행동
- 지표: 최대 절대 오차, cosine 유사도
- 노이즈 샘플링이 없는 결정적 모델이라 같은 입력이면 출력이 바로 비교됨
- (선택) LIBERO 시뮬레이터에서 성공률 비교

## 구현 계획 및 분담

| 단계 | 선동인 | 이채은 |
|---|---|---|
| ① 원본 모델 실행 및 비교용 정답 출력 저장 | (공동) PyTorch 원본 실행 환경 구성, 고정 입력 준비<br>비전 특징, LLM 층별 hidden state 저장 | (공동) PyTorch 원본 실행 환경 구성, 고정 입력 준비<br>정책 망 입출력, 최종 행동 저장 |
| ② 가중치 변환 및 로더 구현 | DINOv2, SigLIP, 프로젝터, Qwen2.5-0.5B 로더 | 정책 망, 로봇 상태 프로젝터, 액션 쿼리 로더(LayerScale, 게이트 사전 곱 포함) |
| ③ 모델 그래프 구현 (필요시 커스텀 노드 및 커널) | Prismatic VLM 그래프, 층별 hidden state 추출 | RoPE 변형 노드와 셰이더, Bridge Attention 정책 24블록 |
| ④ 전처리·후처리 및 demo.cpp 구현 | 이미지 전처리, 토크나이저, 프롬프트 구성 | 행동 역정규화, demo.cpp |
| ⑤ 원본 모델과 출력 비교 및 팀원 GPU에서 교차 실행 | 맡은 구간 단계별 비교 → 전체 파이프라인 비교 | 맡은 구간 단계별 비교 → 전체 파이프라인 비교 |

교차 실행 GPU: AMD RX 9070 XT(이채은) / 선동인 GPU: (RTX 3070)
