# vLLM interview notes

## Five-minute explanation

### 0:00-0:40 - Problem and boundary

The project previously had configurable LLM clients but no measured local
serving backend. I deployed Qwen2.5-1.5B-Instruct with vLLM on one RTX 4090,
connected it through the existing Provider abstraction, and built a streaming
benchmark. The scope is single-GPU serving and client-observed performance, not
vLLM core modification or multi-GPU production orchestration.

### 0:40-1:30 - Request path

`Settings` chooses `llm_provider=vllm`. The factory creates `VLLMClient`, which
sends an OpenAI-compatible chat-completions request. vLLM tokenizes and prefills
the prompt, schedules decode iterations with other active requests, stores KV
state in paged blocks and streams deltas back. The benchmark timestamps request
start, first text and stream completion, then reads the final usage event.

### 1:30-2:30 - Measurement design

I fixed the model, server parameters, sampling policy and tokenizer-generated
prompts. The matrix covers concurrency 1/4/8/16, exact input lengths
128/512/2048 and fixed outputs 128/256. Each group has three excluded warm-ups
and 20 measured requests. Raw JSONL contains TTFT, E2E, TPOT, token usage,
status and error per request.

### 2:30-3:40 - Results

All 480 controlled-baseline requests succeeded. Output throughput grew from
about 228-235 tok/s at concurrency 1 to 1775-2060 tok/s at concurrency 16.
The cost was higher TTFT: the longest/highest-concurrency cases reached about
130 ms P95. Active GPU SM utilization averaged about 98%, so the matrix was
actually exercising the GPU rather than measuring an idle or CPU-only path.

### 3:40-4:30 - Interpretation

Continuous batching improves aggregate throughput by combining active requests
at iteration boundaries, but queueing and prefill competition increase first
token latency. Longer prompts mostly affect prefill and TTFT; longer outputs add
decode steps and therefore E2E. TPOT isolates the post-first-token generation
phase better than E2E alone.

### 4:30-5:00 - Engineering judgment

An initial natural-EOS run had unequal output work, so I added an explicit
fixed-output mode and matrix-level tests, then reran the baseline. I also tested
OMP threads 16 versus 1. The paired result was neutral, so I retained OMP=1 to
remove a warning but did not claim a speedup. Next I would test SLO goodput,
arrival rates, prefix caching, chunked prefill and larger models.

## Ten likely follow-ups

1. **Why can an OpenAI client call vLLM?** vLLM implements compatible HTTP
   routes and request/response schemas; the Provider isolates endpoint, model,
   authentication, timeout and error handling from application logic.
2. **Prefill versus decode?** Prefill processes the full prompt in parallel and
   dominates TTFT for long inputs. Decode appends one token per sequence per
   iteration and dominates long-output E2E/TPOT.
3. **What is in KV cache?** Per-layer attention keys and values for previous
   tokens. Queries are only needed for the current step, so they are not cached.
4. **Why PagedAttention?** It manages KV memory in blocks to reduce fragmentation
   and allow non-contiguous allocation; it does not change attention's basic
   arithmetic complexity.
5. **Continuous versus static batching?** Static batches wait for the whole
   batch to finish. Continuous batching admits and removes sequences at
   iteration boundaries, reducing idle capacity from unequal sequence lengths.
6. **Why does throughput rise while TTFT worsens?** Larger active batches use
   the GPU efficiently, but new requests compete for scheduler and prefill time.
7. **Is TTFT a pure GPU metric?** No. It is client-observed and includes local
   HTTP, serialization and scheduling. The loopback setup minimizes, but does
   not eliminate, non-engine overhead.
8. **Why force output length?** Early EOS changed the amount of decode work in
   145/480 exploratory requests. Fixed lengths make paired performance groups
   comparable; natural EOS remains useful for realistic application workloads.
9. **Did OMP=1 optimize performance?** No measurable improvement: median
   throughput delta was +0.04%. It removes a runtime warning, so it is an
   operational cleanup rather than a benchmark win.
10. **What would change with 7B?** More weight memory and compute reduce KV
    capacity and throughput, increase latency and may require lower context,
    quantization or a larger/multiple GPU setup. It must be measured rather than
    extrapolated directly from the 1.5B result.
