"""Direct NIXL benchmark for two local endpoints. Print aggregate timings only."""

import asyncio
from collections import Counter
import json
import math
import re
import statistics
import sys
import time
import uuid

import httpx
from transformers import AutoTokenizer

label, kind, n, cc = sys.argv[1:]
n, cc = int(n), int(cc)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
prompts = []
for i in range(n):
    answer = (
        "RESULT="
        + str(1000 + i)
        + "\n"
        + "\n".join(
            [
                "An apple is red.",
                "The bird has two wings.",
                "A child counts three small stones.",
                "Water fills the blue cup.",
                "The garden has green trees.",
                "Four books lie on the wooden desk.",
                "The sun rises above the quiet hill.",
            ][: 2 + i % 6]
        )
    )
    task = (
        "Copy only the ANSWER block exactly, one line at a time. Stop after its final line.\nANSWER:\n"
        + answer
        + "\nEND ANSWER. /no_think"
    )
    unit = "The river flows past fields and trees. "

    def ids(k):
        return tok.apply_chat_template(
            [dict(role="user", content=unit * k + "\n" + task)],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )

    k = 40
    v = ids(k)
    while len(v) > 512:
        k -= 1
        v = ids(k)
    while len(ids(k + 1)) <= 512:
        k += 1
        v = ids(k)
    prompts.append((v, 1000 + i))
now = time.monotonic_ns


async def main():
    connections = [dict(P=0, D=0) for _ in range(cc)]
    clients = []
    rows = []

    def trace(slot, role):
        async def event(name, info):
            if name.endswith("connect_tcp.complete"):
                connections[slot][role] += 1

        return event

    def port(response):
        stream = response.extensions.get("network_stream")
        value = stream.get_extra_info("client_addr") if stream else None
        return value[1] if value else None

    for slot in range(cc):
        pair = {}
        for role, target in [("P", 8100), ("D", 8200)]:
            pair[role] = httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{target}",
                limits=httpx.Limits(
                    max_connections=1,
                    max_keepalive_connections=1,
                    keepalive_expiry=None,
                ),
                http2=False,
                trust_env=False,
                timeout=120,
            )
        clients.append(pair)

    async def prepare(slot):
        for role in ["P", "D"]:
            ports = []
            for _ in range(2):
                response = await clients[slot][role].get(
                    "/health", extensions={"trace": trace(slot, role)}
                )
                response.raise_for_status()
                await response.aread()
                ports.append(port(response))
            assert connections[slot][role] == 1 and ports[0] == ports[1]

    try:
        await asyncio.gather(*(prepare(slot) for slot in range(cc)))
        iterator = iter(range(n))
        start = now()

        async def worker(slot):
            for i in iterator:
                prompt, expected = prompts[i]
                rid = label + "x%03d" % i + "-" + uuid.uuid4().hex[:8]
                transfer = "xfer-" + uuid.uuid4().hex
                base = dict(
                    model="Qwen/Qwen3-0.6B",
                    prompt=prompt,
                    max_tokens=int(kind) if kind != "natural" else 256,
                    temperature=0,
                    seed=42,
                    stream=True,
                    return_token_ids=True,
                    stream_options=dict(include_usage=True),
                    ignore_eos=kind != "natural",
                )
                pre = dict(base, max_tokens=1, stream=False)
                pre.pop("stream_options")
                pre["kv_transfer_params"] = dict(
                    do_remote_decode=True,
                    do_remote_prefill=False,
                    remote_engine_id=None,
                    remote_block_ids=None,
                    remote_host=None,
                    remote_port=None,
                    transfer_id=transfer,
                )
                headers = {"X-Request-Id": rid}
                p_send = now()
                response = await clients[slot]["P"].post(
                    "/v1/completions",
                    json=pre,
                    headers=headers,
                    extensions={"trace": trace(slot, "P")},
                )
                response.raise_for_status()
                await response.aread()
                obj = response.json()
                p_return = now()
                meta = obj.get("kv_transfer_params")
                assert (
                    meta
                    and meta.get("do_remote_prefill")
                    and not meta.get("do_remote_decode")
                    and meta.get("remote_num_tokens") == len(prompt)
                )
                assert obj["choices"][0]["finish_reason"] == "length"
                assert obj["id"] == "cmpl-" + rid, "P external request id mismatch"
                assert meta.get("transfer_mode") == "pull", "not NIXL pull"
                paired = bool(
                    re.fullmatch(
                        re.escape(obj["id"]) + r"(?:-[a-f0-9]{8})?",
                        str(meta["remote_request_id"]),
                    )
                )
                assert paired, "formal response/remote request mismatch"
                grant = dict(meta, transfer_id=transfer)
                body = dict(base, kv_transfer_params=grant)
                first = None
                text = ""
                usage = None
                d_ids = set()
                saw_done = False
                d_send = now()
                async with clients[slot]["D"].stream(
                    "POST",
                    "/v1/completions",
                    json=body,
                    headers=headers,
                    extensions={"trace": trace(slot, "D")},
                ) as decode:
                    decode.raise_for_status()
                    async for line in decode.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data = line[6:].strip()
                        if data == "[DONE]":
                            saw_done = True
                            continue
                        item = json.loads(data)
                        if item.get("id"):
                            d_ids.add(item["id"])
                        if item.get("usage"):
                            usage = item["usage"]
                        for choice in item.get("choices", []):
                            part = choice.get("text") or ""
                            ids = choice.get("token_ids") or []
                            if first is None and (part or ids):
                                first = now()
                            text += part
                done = now()
                assert saw_done, "missing stream completion marker"
                assert d_ids == {obj["id"]}, "D external request id mismatch"
                assert first and usage and usage["completion_tokens"] > 0
                actual = usage["completion_tokens"]
                match = re.search(r"^\s*RESULT\s*=\s*(\d+)", text)
                if kind != "natural":
                    assert actual == int(kind)
                record = dict(
                    ttft_ms=(first - p_send) / 1e6,
                    actual_tokens=actual,
                    correct_prefix=bool(match and int(match[1]) == expected),
                )
                assert p_return <= d_send <= first <= done
                rows.append(record)

        await asyncio.gather(*(worker(slot) for slot in range(cc)))
        end = now()
        assert all(
            x["P"] == x["D"] == 1 for x in connections
        ), "connection was recreated"
        times = sorted(x["ttft_ms"] for x in rows)
        hist = dict(Counter(x["actual_tokens"] for x in rows))
        summary = dict(
            label=label,
            kind=kind,
            n=n,
            cc=cc,
            duration_ns=end - start,
            ttft_p50_ms=statistics.median(times),
            ttft_p95_ms=times[math.ceil(0.95 * n) - 1],
            request_throughput=n / ((end - start) / 1e9),
            output_throughput=sum(x["actual_tokens"] for x in rows)
            / ((end - start) / 1e9),
            actual_length_hist=hist,
            correct_prefix=sum(x["correct_prefix"] for x in rows),
        )
        assert summary["correct_prefix"] == n
        print(json.dumps(summary))
    finally:
        await asyncio.gather(*(c.aclose() for pair in clients for c in pair.values()))


if __name__ == "__main__":
    asyncio.run(main())
