## Hi, I'm thisish3 👋

I work on **LLM inference infrastructure**: serving engines, GPU kernels, collective communication, and the systems around them.
I build small versions of real systems, measure them, and when a number looks wrong I follow it until I find the bug, then fix it upstream.

[![Blog](https://img.shields.io/badge/Blog-thisish3.tistory.com-EB531F?style=flat-square&logo=tistory&logoColor=white)](https://thisish3.tistory.com)
![C++](https://img.shields.io/badge/C++-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Rust](https://img.shields.io/badge/Rust-000000?style=flat-square&logo=rust&logoColor=white)
![Go](https://img.shields.io/badge/Go-00ADD8?style=flat-square&logo=go&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Triton](https://img.shields.io/badge/Triton-555555?style=flat-square)
![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?style=flat-square&logo=kubernetes&logoColor=white)

### ✨ Highlights

- **Hugging Face Transformers** [#51359](https://github.com/huggingface/transformers/pull/51359) *(merged)*: Falcon's eager attention added the ALiBi bias twice, wrong since v4.45. Fixed it, then moved Falcon onto the shared attention interface with the maintainers; that also fixed static-cache generation for multi-query (Falcon-7B style) models.
- **vLLM** [#70241](https://github.com/vllm-project/vllm/pull/70241): Falcon silently ignored `--kv-cache-dtype fp8`. Found with my own accuracy harness: fp8 changed nothing, and the KV cache held the same number of tokens.
- **NVIDIA Dynamo** [#477](https://github.com/ai-dynamo/frontend-crates/pull/477) [#481](https://github.com/ai-dynamo/frontend-crates/pull/481) [#482](https://github.com/ai-dynamo/frontend-crates/pull/482) *(merged)*: a differential fuzzer for streaming parsers found reasoning tags leaking to users when tokens arrive in one chunk.
- **PyTorch Helion / Triton** [helion#4905](https://github.com/pytorch/helion/issues/4905): a differential fuzzer for Helion kernels found loop accumulators silently returning wrong results (`acc -= x.sum()` flipped the sign, `acc += amax(x)` gave `-inf`), and the autotuner rejected the configs that were right. Traced it to a Triton pass and validated the open Triton fix [#12352](https://github.com/triton-lang/triton/pull/12352) from source: 28 wrong and 11 crashing cases out of 120 on Triton main, all 120 correct with the fix.
- **llm-d router** [#3828](https://github.com/llm-d/llm-d-router/pull/3828) *(merged)*: a differential test against vLLM KV events found repeated images turning a whole prompt into a cache miss.

<p align="center"><img src="stack.png" alt="Where my work sits in the LLM serving stack: ttalkkak at agents and gateway, llm-d router and NVIDIA Dynamo contributions in routing and parsing, vLLM, Transformers and SGLang contributions at engines and models, kernelref, nanogemm and nanogemm-rs at kernels, nanoccl at collective communication" width="860"></p>

### 🛠️ Projects

| Project | What it is |
|---|---|
| [**kernelref**](https://github.com/Thisish3/kernelref) | A referee for kernel-writing AI agents. Runs a candidate kernel in its own process and decides whether it is correct (including hidden shapes), whether it cheated (6 caught patterns, each with a cheating kernel in the test suite), and whether it is really faster (interleaved timing, 95% interval). Includes an agent runtime and a backend for FuriosaAI's [furiosa-opt](https://github.com/furiosa-ai/furiosa-opt) NPU kernels, judged without the chip. |
| [**vllm-accuracy-diff**](https://github.com/Thisish3/vllm-accuracy-diff) | vLLM attention backends × KV dtypes × models (60 configs) compared token by token with Transformers, plus serving-feature benchmarks with confidence intervals. Found the vLLM and Transformers bugs above. |
| [**nanogemm**](https://github.com/Thisish3/nanogemm) | FP32 SGEMM in CUDA, step by step to a `cp.async` pipeline on an RTX 3060 Ti: 109 → 8,775 GFLOPS, **94.4% of cuBLAS**, each step explained with Nsight Compute. [Blog (Korean)](https://thisish3.tistory.com/category/%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8/nanogemm) |
| [**nanogemm-rs**](https://github.com/Thisish3/nanogemm-rs) | The same path in Rust on CPU: a packed ARM NEON micro-kernel at **93% of the measured single-core FMA peak** on Apple M2. |
| [**nanoccl**](https://github.com/Thisish3/nanoccl) | An NCCL/RCCL-style collective library: the NCCL API on CPU and GPU (CUDA IPC) buffers, bit-identical results, a `torch.distributed` backend and an MPI-free bootstrap for `torchrun`. [Blog (Korean)](https://thisish3.tistory.com/category/%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8/nanoccl) |
| **ttalkkak** | An AI infrastructure software stack an inference-chip vendor could ship with its chip, so a cloud provider can run an AI agent service on it: gateway (Envoy AI Gateway + llm-d + vLLM), tenants and API keys, browser login, power-based token cost and billing, operator console, terminal agent for end users |

### 🤝 Open-source contributions

| Project | PR | Status |
|---|---|---|
| NVIDIA Dynamo frontend | [#477](https://github.com/ai-dynamo/frontend-crates/pull/477) strip a force-reasoning `<think>` that follows text in one chunk | ✅ Merged |
| NVIDIA Dynamo frontend | [#481](https://github.com/ai-dynamo/frontend-crates/pull/481) hold back a partial force-reasoning start tag after a prefix | ✅ Merged |
| NVIDIA Dynamo frontend | [#482](https://github.com/ai-dynamo/frontend-crates/pull/482) extend the unified chunk-invariance conformance test | ✅ Merged |
| llm-d router | [#3828](https://github.com/llm-d/llm-d-router/pull/3828) use the event offset to keep repeated multimodal items in many:1 KV-event realignment | ✅ Merged |
| Transformers | [#51359](https://github.com/huggingface/transformers/pull/51359) Falcon: don't add ALiBi twice in eager; shared attention interface; report `num_key_value_heads` | ✅ Merged |
| vLLM | [#70241](https://github.com/vllm-project/vllm/pull/70241) pass `cache_config` to Falcon attention so `--kv-cache-dtype` applies | ⏳ Open |
| NVIDIA Dynamo | [#16399](https://github.com/ai-dynamo/dynamo/pull/16399) pick a complete tool call in Responses streaming when `parallel_tool_calls` is false | ⏳ Open |
| GuideLLM | [#1546](https://github.com/vllm-project/guidellm/pull/1546) count output tokens from the response text when usage is missing | ⏳ Open |
| SGLang | [#46298](https://github.com/sgl-project/sglang/pull/46298) hunyuan streaming: skip calls to undefined tools, as non-streaming parsing does | ⏳ Open |

**Bug reports** (each with a minimal reproduction run on my GPU)

| Project | Issue |
|---|---|
| PyTorch Helion | [#4905](https://github.com/pytorch/helion/issues/4905) loop accumulator updated by a different-op reduction returns wrong results; autotuner rejects correct configs |
| Hugging Face Transformers | [#51706](https://github.com/huggingface/transformers/issues/51706) GPT-Neo with Flash Attention 2 ignores the 256-token local attention window |
| NVIDIA TileGym | [#235](https://github.com/NVIDIA/TileGym/issues/235) FP8 tests are skipped only on sm80, so they run and fail on sm86 |

<details>
<summary>Reviews and closed PRs</summary>

- llm-d router [#4138](https://github.com/llm-d/llm-d-router/pull/4138) (another contributor's fix, merged): I ran my differential harness from #3811 on it to confirm the 8 failing salt + multimodal cases were gone.
- Triton [#12352](https://github.com/triton-lang/triton/pull/12352) (another contributor's fix, open): built it from source and confirmed it fixes every case in Helion #4905.
- SGLang [#46295](https://github.com/sgl-project/sglang/pull/46295) minimax-m2 streaming parameters leaking into the next call: reported in [#46293](https://github.com/sgl-project/sglang/issues/46293); fixed on main by [#36691](https://github.com/sgl-project/sglang/pull/36691), so I verified the fix with my tests and closed it.
- FuriosaAI furiosa-perf [#15](https://github.com/furiosa-ai/furiosa-perf/pull/15) keep the hardware monitor alive after one bad sample, and issue [#16](https://github.com/furiosa-ai/furiosa-perf/issues/16) wrong GPUs with `data_parallel_size > 1`: closed after the maintainers' monitor rewrite [#17](https://github.com/furiosa-ai/furiosa-perf/pull/17) fixed both; I checked the new code before closing.
- vLLM [#56040](https://github.com/vllm-project/vllm/pull/56040) honor `VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=0` on RDNA: closed, maintainers preferred `--attention-backend`.
- SGLang [#39075](https://github.com/sgl-project/sglang/pull/39075) fail clearly when DCP decode hits the LSE-less aiter path: closed, superseded by AMD's full fix [#34432](https://github.com/sgl-project/sglang/pull/34432).

</details>

<details>
<summary>🧪 Experiments</summary>

**Serving and deployment**
- [vllm-serving-tuning-practice](https://github.com/Thisish3/vllm-serving-tuning-practice): continuous batching throughput, prefix caching TTFT, and decode memory-bandwidth utilization on an RTX 3060 Ti
- [vllm-k8s-deploy-practice](https://github.com/Thisish3/vllm-k8s-deploy-practice): vLLM on Kubernetes with rolling updates, HPA, and a CI latency regression gate, then real vLLM on an RTX 3060 Ti node (k3s on WSL2, throughput within 0.4% of bare Docker over 5 repeated runs)

**Agent workloads**
- [agentic-loop-bottleneck-practice](https://github.com/Thisish3/agentic-loop-bottleneck-practice): real vLLM tool-calling loops; structured decoding reliability, a LangGraph agent profiled with NeMo Agent Toolkit and Nsight Systems, fp16 vs fp8 KV cache
- [harness-cpu-overhead-practice](https://github.com/Thisish3/harness-cpu-overhead-practice): CPU overhead in the agent harness, framed with Amdahl's Law
- [gil-scheduling-practice](https://github.com/Thisish3/gil-scheduling-practice): does LangGraph's parallel node execution use multiple cores under the GIL?

**Kernels, communication, and hardware**
- [vllm-kernel-practice](https://github.com/Thisish3/vllm-kernel-practice): Triton versions of vLLM CUDA kernels
- [allreduce-practice](https://github.com/Thisish3/allreduce-practice): naive, ring, and recursive-doubling allreduce in C with a cost model, plus transfer/compute overlap on a real GPU (grew into nanoccl)
- [lpu-compiler-practice](https://github.com/Thisish3/lpu-compiler-practice): toy instruction-block DSL and register allocator modeled on an LPU
- [bloom-filter-ngram-practice](https://github.com/Thisish3/bloom-filter-ngram-practice): Bloom filter n-gram pre-filter modeled on vLLM's n-gram speculative decoding

</details>

### ✍️ Writing

Korean tech blog at [thisish3.tistory.com](https://thisish3.tistory.com): LLM inference optimization (KV cache, speculative decoding, sparse/hybrid attention), serving-engine code reading (vLLM, SGLang), how I found and verified bugs, and dev logs for the projects above.

### 📜 Certifications

- [NVIDIA-Certified Associate: AI Infrastructure and Operations](https://credential.nvidia.com/653e6703-6768-4f7a-915e-881082a6ae42#acc.VApHL57v) (2026)
- [AMD ROCm Certified Associate](https://www.credly.com/badges/45e95f00-23fe-4812-a1a8-6228d7d95075) (2026)
