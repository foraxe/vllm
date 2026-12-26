"""Use the same synthetic inputs as direct.py through the upstream toy proxy."""

import asyncio
import json
import math
import re
import statistics

import aiohttp
from direct import cc, kind, label, n, now, prompts


async def main():
    sem = asyncio.Semaphore(cc)
    rows = []
    start = now()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as c:

        async def one(i):
            async with sem:
                ids, expected = prompts[i]
                text = ""
                usage = None
                first = None
                send = now()
                body = dict(
                    model="Qwen/Qwen3-0.6B",
                    prompt=ids,
                    max_tokens=int(kind) if kind != "natural" else 256,
                    temperature=0,
                    seed=42,
                    stream=True,
                    return_token_ids=True,
                    stream_options=dict(include_usage=True),
                    ignore_eos=kind != "natural",
                )
                async with c.post(
                    "http://127.0.0.1:8000/v1/completions", json=body
                ) as response:
                    assert response.status == 200, ("http", response.status)
                    async for raw in response.content:
                        if not raw.startswith(b"data: "):
                            continue
                        data = raw[6:].strip()
                        if data == b"[DONE]":
                            break
                        obj = json.loads(data)
                        if obj.get("usage"):
                            usage = obj["usage"]
                        for ch in obj.get("choices", []):
                            t = ch.get("text", "")
                            v = ch.get("token_ids") or []
                            if first is None and (t or v):
                                first = now()
                            text += t
                assert first and usage and usage["completion_tokens"] > 0, (
                    "missing completion usage/first",
                    i,
                )
                actual = usage["completion_tokens"]
                m = re.search(r"^\s*RESULT\s*=\s*(\d+)", text)
                if kind != "natural":
                    assert actual == int(kind), ("length", i, actual)
                rows.append(
                    ((first - send) / 1e6, actual, bool(m and int(m[1]) == expected))
                )

        await asyncio.gather(*(one(i) for i in range(n)))
    elapsed = (now() - start) / 1e9
    assert len(rows) == n and all(row[2] for row in rows)
    tt = sorted(row[0] for row in rows)
    print(
        json.dumps(
            dict(
                label=label,
                kind=kind,
                n=n,
                cc=cc,
                duration_s=elapsed,
                ttft_p50_ms=statistics.median(tt),
                ttft_p95_ms=tt[math.ceil(0.95 * n) - 1],
                output_throughput=sum(row[1] for row in rows) / elapsed,
            )
        )
    )


asyncio.run(main())
