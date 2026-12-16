# A1 학습 노트: Llama3 구현 읽기

WBS의 A1(빌드 환경, `demo-llama3` 실행, Llama3 로더·모델 기여 가이드 정독)을 위한 노트입니다. 다음 작업인 A4(Qwen2.5 로더·디코더)를 바로 시작할 수 있게, Llama3 코드를 읽으면서 Qwen2.5에서 달라질 곳을 함께 적었습니다.

읽는 순서는 아래와 같습니다. 파일 셋을 합쳐도 400줄이 안 됩니다.

1. [net.h](../production/llama3/net.h) — 모델 구조 (168줄)
2. [meta-weights.h](../production/llama3/meta-weights.h) — 체크포인트 로더 (84줄)
3. [demo.cpp](../production/llama3/demo.cpp) — 실행 순서
4. [모델 기여 가이드](../../docs/ko/contributing/models.md) — 위 세 파일이 왜 그렇게 생겼는지

---

## 1. 빌드와 실행 (이 PC 기준)

| 항목 | 값 |
|---|---|
| GPU | NVIDIA GeForce RTX 3070 (드라이버 610.88) |
| 컴파일러 | Visual Studio Community 2026 (MSVC 14.51) |
| Vulkan SDK | 1.4.363.0 (glslc 포함) |
| CMake | 4.4.4 |

```powershell
git submodule update --init --recursive
```

```powershell
cmake -S . -B build
```

```powershell
cmake --build build --target demo-llama3 --config Release
```

```powershell
.\build\bin\Release\demo-llama3.exe
```

실행 결과 (2026-12-16):

| 항목 | 값 |
|---|---|
| 가중치 로드 | 2.3초 |
| Prefill | 29토큰 13ms |
| Decode | 128토큰 1249ms (토큰당 약 9.8ms, 약 100 tok/s) |
| 출력 | 프롬프트에 이어 영어 문장이 자연스럽게 생성됨 |
| 시간 비중 | Linear가 GPU 시간의 84~90% |

- 처음 빌드가 실패했던 원인: `external/eva` 안의 서브모듈(SPIRV-Reflect)이 비어 있었습니다. 위 첫 줄의 `--recursive`가 필요합니다.
- 체크포인트와 토크나이저는 [docs/ko/04-models/llama3.md](../../docs/ko/04-models/llama3.md)의 unsloth 미러 경로로 받았습니다.
  - `data/ckpts/llama3/meta/3.2-1B/model.safetensors` (2.47GB)
  - `data/tokenizers/llama3/tokenizer.json`
- 빌드 경고 C4819가 많이 나옵니다. 한국어 Windows(코드 페이지 949)에서 MSVC가 UTF-8 소스를 읽을 때 나는 경고이고, 이번 빌드와 실행에는 문제가 없었습니다.
- PowerShell에서 실행하면 데모의 상자 문자(`─`, `▶`)가 깨져 보입니다. 먼저 `[Console]::OutputEncoding = [Text.Encoding]::UTF8`을 실행하면 줄어듭니다. 결과에는 영향이 없습니다.

---

## 2. vAi 모델의 세 파일

모델 하나는 세 파일로 나뉩니다. 이 구분이 이 저장소의 가장 중요한 약속입니다.

| 파일 | 하는 일 | 모르는 것 |
|---|---|---|
| `net.h` | 노드를 연결해 그래프를 만든다 | 체크포인트 파일 이름, 키 이름 |
| `<배포명>-weights.h` | 체크포인트 키 → 노드 슬롯에 텐서를 넣는다 | 그래프 연결 방법 |
| `demo.cpp` | 입력 준비 → 실행 → 출력 해석 | 모델 내부 |

VLA-Adapter도 똑같이 `net.h`, `openhelix-weights.h`, `demo.cpp`로 나뉩니다. `net.h` 뼈대는 채은님(B3)이 만들고, 로더는 동인님(A4, A5)이 채웁니다.

---

## 3. net.h 읽기

### 3.1 설정 구조체 두 개

```cpp
struct ModelConfig   // 체크포인트가 정하는 값: 층 수, 차원, 어휘 크기
struct RuntimeConfig // 사용자가 고르는 값: KV 캐시 dtype, 최대 문맥 길이
```

`ModelConfig::_3_2_1B()`처럼 크기별 정적 함수가 설정을 돌려줍니다. 1B 모델은 `lm(16, 2048, 64, 32.0f)`로, 16블록, 임베딩 2048, 헤드 차원 64입니다.

`vai::TransformerConfig`([transformer.h:29](../../vai/groups/transformer.h))의 필드가 곧 "트랜스포머 하나를 설명하는 숫자들"입니다.

| 필드 | 뜻 | Llama 3.2-1B |
|---|---|---|
| `nBlocks` | 블록(층) 수 | 16 |
| `embedDim` | hidden 크기 | 2048 |
| `headDim` | 헤드 하나의 차원 | 64 → Q 헤드 수 = 2048/64 = 32 |
| `numKVHeads` | K/V 헤드 수 (GQA) | 8 |
| `ffnHiddenDim` | FFN 중간 크기 | 8192 |
| `ffnActType` | FFN 활성 함수 | SiLU (SwiGLU) |
| `normEps` | RMSNorm의 eps | 1e-5 (기본값) |
| `ropeCfg` | RoPE 설정 | base 500000 + Llama3 주파수 스케일링 |

### 3.2 멤버와 그래프 연결

```cpp
vai::node::TokenEmbedding embedding;   // 토큰 ID → 벡터
Transformer decoder;                   // 블록 16개 + final RMSNorm
vai::node::Linear lmHead;              // 벡터 → 어휘 점수
vai::node::TopKSampling topkSampling;  // 점수 → 다음 토큰
```

생성자 본문의 이 한 줄이 그래프 전체입니다 ([net.h:99](../production/llama3/net.h)).

```cpp
input("inTokenIds") - embedding - decoder - lmHead - topkSampling - output("nextTokenId");
```

`-` 연산자가 앞 노드의 출력을 뒤 노드의 입력에 잇습니다. 노드는 값으로 멤버 선언합니다. 그래프가 노드 주소를 기억하므로 주소가 바뀌면 안 되기 때문입니다.

### 3.3 Transformer 그룹

`Transformer`는 `vai::group::Transformer<Default, Separate>`의 별칭입니다.

- `Default` = RMSNorm + 게이트 FFN(SwiGLU). `Classic`(GPT-2)은 LayerNorm + 일반 FFN입니다.
- `Separate` = Q, K, V를 따로 된 Linear 세 개로 계산합니다.

블록 하나 안의 노드 이름은 로더에서 그대로 쓰입니다.

| 멤버 | 하는 일 |
|---|---|
| `norm1` | Attention 앞 RMSNorm |
| `mhAttn.projQ/K/V/Out` | Q, K, V, 출력 Linear |
| `norm2` | FFN 앞 RMSNorm |
| `ffn.gateValue` | gate와 up을 한 번에 계산하는 Linear (출력 크기 2 × 8192) |
| `ffn.out` | down Linear |

블록 다음에 `decoder.finalNorm`(RMSNorm)이 붙습니다.

### 3.4 `sliceLastRow` — VLA-Adapter에서 바꿔야 하는 곳

```cpp
.sliceLastRow = true,
```

다음 토큰 하나만 예측하면 되므로, 마지막 블록의 attention 뒤에서 마지막 위치 행만 남기고 버립니다. 계산을 아끼는 장치입니다.

VLA-Adapter는 다음 토큰을 생성하지 않습니다. 대신 **모든 층의 hidden을 위치별로** 정책 망에 넘깁니다. 그래서 A4에서는 `sliceLastRow`를 끄고, `lmHead`와 `topkSampling`도 붙이지 않습니다.

### 3.5 prefill / decode / KV 캐시

Llama3는 토큰을 하나씩 반복 생성합니다. `prefill()`이 프롬프트 전체를 한 번 돌리고, `decode()`가 토큰 하나씩 이어서 돌립니다. 이전 토큰의 K/V는 캐시에 남겨 재사용하고, `resetCache()`가 이를 비웁니다.

VLA-Adapter는 순전파 한 번으로 끝나므로 이 부분은 거의 필요 없습니다. 실행 메서드는 `run()` 하나면 됩니다.

---

## 4. meta-weights.h 읽기

### 4.1 핵심 문법

```cpp
net.embedding["weight"] = vai::Tensor(ckpt["model.embed_tokens.weight"], wDt);
```

| 부분 | 뜻 |
|---|---|
| `net.embedding["weight"]` | 노드의 슬롯 이름 (노드가 정함) |
| `ckpt["model.embed_tokens.weight"]` | safetensors 파일 안의 키 (체크포인트가 정함) |
| `vai::Tensor(..., wDt)` | 읽으면서 dtype 변환 |

로더가 하는 일은 결국 **키와 슬롯을 짝지어 주는 것**입니다.

### 4.2 dtype 규칙

```cpp
const vai::Dtype wDt = net.config().wDefaultDtype;   // Linear·임베딩 가중치
const vai::Dtype normDt = vai::Dtype::Fp32;          // RMSNorm scale은 항상 FP32
```

### 4.3 블록 반복

```cpp
for (uint32_t i = 0; i < nBlocks; ++i)
{
    std::string prefix = "model.layers." + std::to_string(i) + ".";
    auto& block = net.decoder.blocks[i];
    loadRMSNorm(block.norm1, prefix + "input_layernorm.weight");
    loadLin(block.mhAttn.projQ, prefix + "self_attn.q_proj.weight");
    ...
}
```

블록마다 같은 패턴이라 `loadLin`, `loadRMSNorm` 람다로 줄였습니다.

### 4.4 세 가지 변형

키 하나를 슬롯 하나에 넣는 단순한 경우 말고, 이 로더에는 변형이 세 가지 있습니다.

1. **두 텐서를 이어 붙임:** 체크포인트는 `gate_proj`와 `up_proj`가 따로 있습니다. vAi의 `gateValue`는 둘을 한 Linear로 계산하므로 `vai::concat`으로 행을 쌓습니다. gate가 먼저입니다.
2. **슬롯 공유:** Llama 3.2는 lm_head가 임베딩과 같은 가중치를 씁니다(tied). 체크포인트에 `lm_head` 키가 없고, 같은 텐서를 두 슬롯에 대입합니다.
3. **bias 없음:** Llama3의 Linear에는 bias가 없어서 `"bias"` 슬롯을 비워 둡니다. 비어 있으면 적용되지 않습니다 ([linear.h:62](../../vai/nodes/linear.h)).

### 4.5 경로를 정하는 함수

```cpp
template <>
inline void loadWeights<"meta", llama3::Net>(llama3::Net& net)
{
    std::string dir = std::string(VAI_DATA_DIR "/ckpts/llama3/meta/") + net.modelCfg.variant;
    llama3::meta::loadWeights(net, vai::Checkpoint(dir));
}
```

파일 경로를 고르는 함수와 슬롯을 채우는 함수가 나뉘어 있습니다. `vai::Checkpoint(dir)`는 폴더 안의 `.safetensors`를 전부 엽니다. VLA-Adapter에서는 이 덕분에 VLM 파일과 변환한 정책 망 파일을 한 폴더에 두고 같이 읽을 수 있습니다.

---

## 5. demo.cpp 읽기

[demo.cpp](../production/llama3/demo.cpp)의 `main()`은 기여 가이드 4절의 순서 그대로입니다.

1. `ModelConfig`를 고르고 `Net` 생성 (`wDefaultDtype = Fp16`)
2. `loadWeights<"meta">(net)`
3. `utils::Tokenizer`로 프롬프트 → 토큰 ID
4. `Tensor({ promptLength }).setData(ids.data())`로 입력 텐서 생성
5. 워밍업 1회 → `resetCache()` → 실제 `prefill()`·`decode()` 반복, 시간 측정
6. `printProfile()`로 노드별 GPU 시간 출력

`setProfileTags()`는 같은 모양의 노드를 한 줄로 묶어 프로파일을 보기 좋게 만드는 함수입니다. 동작에는 영향이 없어 VLA-Adapter 1단계에서는 생략해도 됩니다.

---

## 6. A4(Qwen2.5)로 가져갈 것

Llama3 로더에서 Qwen2.5로 바꿀 곳입니다. 아래 수치는 공개된 Qwen2.5-0.5B 설정 기준이고, VLA-Adapter의 체크포인트에서 실제 값은 **B2 조사표로 확인**해야 합니다 (특히 어휘 크기는 Prismatic이 토큰을 추가했을 수 있음).

| 항목 | Llama 3.2-1B | Qwen2.5-0.5B (확인 필요) | A4에서 할 일 |
|---|---|---|---|
| 블록 수 | 16 | 24 | `ModelConfig` 값 변경 |
| hidden | 2048 | 896 | 〃 |
| Q / KV 헤드 | 32 / 8 | 14 / 2 | 〃 (headDim 64) |
| FFN 중간 | 8192 | 4864 | 〃 |
| RMSNorm eps | 1e-5 | 1e-6 | `normEps` 지정 |
| RoPE | base 500000 + 스케일링 | base 1000000, 스케일링 없음 | `ropeCfg`를 새로 씀. Llama3 것 복사 금지 |
| QKV bias | 없음 | **있음** | 로더에서 `q/k/v_proj.bias`를 `"bias"` 슬롯에 넣음 |
| lm_head | 임베딩과 공유 | 사용 안 함 | VLA는 토큰을 생성하지 않음 |
| `sliceLastRow` | true | **false** | 모든 위치의 hidden이 필요 |
| 출력 | 다음 토큰 ID | **층별 hidden 25개** (임베딩 출력 + 24층) | 그래프에서 층마다 출력을 뽑는 방법은 채은님의 `net.h` 뼈대(B3)를 따름 |
| 입력 | 토큰 ID | **덤프한 LLM 입력 임베딩** (1단계) | `embedding` 노드 없이 decoder에 바로 입력 |
| 키 접두사 | `model.layers.N.` | Prismatic 안에서는 `llm_backbone.llm.model.layers.N.` 같은 형태일 가능성 | B2 조사표의 키 목록을 따름 |

---

## 7. 셀프 체크

A1을 끝냈다면 아래 질문에 답할 수 있어야 합니다. 채은님과 30분 리뷰할 때 쓰면 됩니다.

1. `ModelConfig`와 `RuntimeConfig`에는 각각 무엇이 들어가나요?
2. `net.embedding["weight"]`에서 `"weight"`는 누가 정한 이름이고, `ckpt["..."]` 안의 문자열은 누가 정한 이름인가요?
3. RMSNorm scale은 왜 `wDefaultDtype`이 아니라 FP32로 읽나요?
4. `gateValue`에 `concat`을 쓰는 이유는? 순서가 바뀌면 어떻게 되나요?
5. Llama3에서 `sliceLastRow = true`인 이유와, VLA-Adapter에서 false여야 하는 이유는?
6. Qwen2.5 로더에서 Llama3 로더 대비 추가해야 하는 슬롯은?
