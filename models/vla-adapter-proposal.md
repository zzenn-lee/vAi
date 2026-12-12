# 모델 후보: VLA-Adapter

## 1. 모델명 및 원본 링크

- VLA-Adapter Pro (OpenHelix-Team), MIT
- 모델: https://huggingface.co/VLA-Adapter/LIBERO-Spatial-Pro
- 전체 체크포인트: https://huggingface.co/VLA-Adapter
- VLM: https://huggingface.co/Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b
- 코드: https://github.com/OpenHelix-Team/VLA-Adapter

## 2. 모델 크기 및 입력 조건

- 크기: VLM 약 1B(BF16) + Pro 정책 망 체크포인트 약 436MB (`action_head--checkpoint.pt`)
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
| 로드 시 처리 | DINOv2 LayerScale과 정책 망 게이트(tanh(g))를 해당 Linear의 weight와 bias에 곱해 둠. 정책 망·상태 프로젝터의 `.pt`를 `.safetensors`로 변환 |
| 그래프 구성 | 24층 hidden state에서 이미지 패치와 액션 쿼리 64개 위치 추출, 학습된 액션 쿼리 임베딩 삽입 |
| CPU | 이미지 전처리(DINOv2, SigLIP 정규화 각각), Qwen2.5 토크나이저, 로봇 상태 정규화, 행동 역정규화 |

## 4. 원본 모델과의 결과 비교 방법

- 고정 입력(LIBERO 이미지 2장, 지시문, 로봇 상태)으로 PyTorch 원본을 실행해 중간·최종 텐서를 저장
- 비교 지점: 비전 특징, LLM 층별 hidden state, 정규화된 행동(8×7), 역정규화된 최종 행동
- 지표: 최대 절대 오차, cosine 유사도
- 노이즈 샘플링이 없는 결정적 모델이라 같은 입력이면 출력이 바로 비교됨
- (선택) LIBERO 시뮬레이터에서 성공률 비교

## 구현 계획 및 분담

세부 작업, 공수, 주간 일정은 [WBS](vla-adapter-wbs.md)를 따릅니다. 마감은 2027-01-20이고, 1단계와 2단계를 마감까지 약속합니다.

분담 원칙: 이채은이 원본 명세(형상, 마스크, 사용할 층, 가중치 접기 규칙)를 정하고 예제가 없는 부분을 맡습니다. 선동인은 그 명세와 기존 모델 코드를 따라 구현합니다.

| 단계 | 선동인 | 이채은 |
|---|---|---|
| ① 원본 모델 실행 및 비교용 정답 출력 저장 | 고정 입력 준비<br>C++ 비교 유틸(cosine 유사도, 최대 절대 오차) | 원본 조사표(명세, 일치 판정 기준)<br>PyTorch 원본 실행 환경, FP32 중간 텐서 덤프 |
| ② 가중치 변환 및 로더 구현 | Qwen2.5-0.5B 로더<br>정책 망·로봇 상태 프로젝터·액션 쿼리 로더(게이트 사전 곱, `.pt` 변환 포함)<br>SigLIP·프로젝터 로더 | DINOv2 로더(LayerScale 사전 곱 포함) |
| ③ 모델 그래프 구현 (필요시 커스텀 노드 및 커널) | Qwen2.5 디코더(층별 hidden 출력)<br>RoPE 변형 노드의 Python 바인딩과 테스트<br>SigLIP 타워, 프로젝터 | `net.h` 뼈대<br>RoPE 변형 노드와 셰이더<br>Bridge Attention 정책 24블록<br>층별 hidden에서 정책 망 입력 추출<br>DINOv2 타워, 입력 임베딩 조립(액션 쿼리 삽입) |
| ④ 전처리·후처리 및 demo.cpp 구현 | 로봇 상태 정규화, 행동 역정규화, demo.cpp<br>(3단계) 이미지 전처리, 토크나이저·프롬프트 구성 | - |
| ⑤ 원본 모델과 출력 비교 및 팀원 GPU에서 교차 실행 | 맡은 구간 비교 → 전체 파이프라인 비교, PR<br>(3단계) RTX 3070 실행, 모델 문서 | 맡은 구간 비교 → 전체 파이프라인 비교<br>(3단계) RX 9070 XT 실행, LIBERO 시뮬레이터 비교 |

교차 실행 GPU: AMD RX 9070 XT(이채은) / 선동인 GPU: (RTX 3070)
