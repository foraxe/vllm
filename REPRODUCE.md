# Reproducing sustained slot pressure on a prefill producer

One host, one GPU per role. The measurements used Python 3.13.13, vLLM revision `c1d9eef4de71734046c61eb6b331b91a423532c1`, PyTorch 2.14.0, NIXL 1.6.0, HTTPX 0.29.0 and Qwen3-0.6B. The exact GPU model is withheld. Both measured arms used identical scheduling instrumentation. The portable scripts below omit that instrumentation and local logging. They have only been checked statically.

## Run both schedulers

Use an isolated checkout at the reported revision with compatible vLLM and NIXL installed in `.venv`, the model cached locally and the included files in the checkout root. Apply the patch once and use the same build for both arms.

```bash
git apply --check slot-aware-prefill.patch
git apply slot-aware-prefill.patch
```

Start the two roles in separate terminals. Set D_GPU and P_GPU to different available device indices. Replace `base` with `candidate` for the proposed arm.

```bash
CUDA_VISIBLE_DEVICES="$D_GPU" bash serve.sh d
CUDA_VISIBLE_DEVICES="$P_GPU" bash serve.sh base
```

When both endpoints are healthy, run this sequence in another terminal. Each concurrency slot holds a separate connection per endpoint. The client waits for the official prefill response, forwards the KV parameters to decode, and reads the entire HTTP stream.

```bash
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
.venv/bin/python direct.py smoke1 8 1 1
.venv/bin/python direct.py smoke2 8 1 1
.venv/bin/python direct.py prime 8 32 8
.venv/bin/python direct.py warm8 8 32 8
.venv/bin/python direct.py warmvar natural 16 8
.venv/bin/python direct.py warm84 84 16 8
.venv/bin/python direct.py measured 8 512 68
```

Run default, proposed, proposed, default with freshly started services each time. For the separate natural-stopping comparison, repeat this order and replace only the measured command with `.venv/bin/python direct.py measured natural 512 68`. This allows EOS with a limit of 256 tokens. During the first original run the client stopped reading at the SSE completion marker for the 32 priming requests. All measured runs consumed the complete HTTP response. Synthetic prompts are about 512 tokens long. Fixed-length runs use greedy decoding and ignore EOS.

## Replay the toy-proxy comparison

Use the same server commands. For each fresh pair of services, start the upstream toy proxy in a third terminal. The proxy client uses aiohttp and reads the stream through the SSE completion marker. In the measured proxy runs the three output settings shared one service lifetime per arm.

```bash
.venv/bin/python tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
  --host 127.0.0.1 --port 8000 \
  --prefiller-host 127.0.0.1 --prefiller-port 8100 \
  --decoder-host 127.0.0.1 --decoder-port 8200
```

Run the client in another terminal. Use the same default, proposed, proposed, default order.

```bash
.venv/bin/python proxy.py warm8 8 32 8
.venv/bin/python proxy.py warmvar natural 16 8
.venv/bin/python proxy.py warm84 84 16 8
.venv/bin/python proxy.py measured 8 512 68
.venv/bin/python proxy.py measured natural 512 68
.venv/bin/python proxy.py measured 84 512 68
```

## Check the workload

Inspect the producer immediately before admission. Count nonempty steps after the producer has admitted at least 68 requests. Count a step as slot-limited if all running requests have submitted their final step, at least one still holds a slot, and the waiting queue exceeds the positive number of remaining slots. With eight free slots, admitting eight from a longer queue counts as a full batch. The measured runs recorded these counts with a local trace. The packaged client measures end-to-end latency and throughput only.

For fixed eight-token output, after the first 68 admissions, the default hit this condition on 108/111 and 110/111 nonempty steps. A producer with little queued work can lose overlap by waiting. The scheduler unit test exercises the mechanism without a network dependency.

## Why the benchmark uses a direct client

The initial toy-proxy runs rarely reproduced the target condition after the opening burst. We switched to a direct client with one persistent connection per role per concurrency slot. For the fixed eight-token comparison we checked the default first and required at least eight consecutive slot-limited steps with complementary batch sizes and a slot-limited fraction of at least 20% after 68 admissions before testing the proposed scheduler. We retained all four natural-stopping runs regardless of slot pressure. The scheduler itself decides independently at each step.

Both paths used 512 requests per run, concurrency 68 and two pairs in opposite order. The following figures are the changes in median TTFT within each pair. Positive values indicate a slowdown.

| Request path and output length | First pair | Second pair |
|---|---:|---:|
| Direct, 8 tokens | −13.22% | −27.10% |
| Direct, natural stopping | +2.83% | +0.39% |
| Toy proxy, 8 tokens | +2.16% | +3.06% |
| Toy proxy, natural stopping | +11.05% | +21.95% |
| Toy proxy, 84 tokens | +1.74% | −2.53% |

With natural stopping through the toy proxy, outputs ranged from 7 to 65 tokens. Median TTFT for the first 68 requests per run fell from 251.39 to 200.41 ms. For the remaining requests it rose from 408.24 to 490.60 ms. The trace records one deferral per run, during the opening burst. It lacks a breakdown of proxy processing time. The direct comparison used the same synthetic inputs and stopping rule. The direct baseline had 13/121 and 27/123 slot-limited steps after 68 admissions. The direct median changed from 123.73 to 102.25 ms for the first 68 requests and from 66.59 to 66.58 ms for the remaining requests. Across all requests, p95 fell from 144.20 to 113.06 ms. Output throughput changed from 10,580.56 to 10,438.37 tokens/s.

## Recalculate the five comparisons

Use `timing.csv` for direct fixed eight-token runs, `natural.csv` for direct natural stopping and `proxy.csv` grouped by `output_setting` for the other three rows. Each file contains only selected numeric or categorical fields. The index is the synthetic input ordinal. The prefix check verifies the requested identifier. It does not establish full token equality.

Group by client path, output setting and scheduler arm. Pool all 1,024 TTFT values in each group and divide nanoseconds by 1,000,000. Use the median and nearest-rank p95. Divide total output tokens by total elapsed seconds, counting each run's duration once. The reported change is 100 × (proposed / default − 1). The two pairs compare the first default with the first proposed run and the second default with the second proposed run. All changes are calculated before rounding.
