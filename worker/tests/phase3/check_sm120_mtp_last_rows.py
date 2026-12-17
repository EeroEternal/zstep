"""Compare batched MTP CUDA Graphs against eager drafting under torchrun on eight SM120 GPUs."""

import os
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace

import torch

from zstep_worker.env_config import WorkerRuntimeConfig
from zstep_worker.models.qwen4_sm120 import Qwen4StepRunner
from zstep_worker.shm_bridge import select_decode_bucket


@torch.inference_mode()
def check(runner: Qwen4StepRunner) -> None:
    torch.manual_seed(46)
    d = runner.mtp_drafter
    dev = runner.device
    states = (d.k_cache, d.v_cache, d.idx_k_comp_cache, d.idx_k_tail)
    runner.page_table_gpu[1:9, :144].copy_(torch.arange(1, 1153, device=dev).view(8, 144))
    failures = []
    for start, lengths in [
        (15, [1, 4]),
        (14, [4, 1, 2]),
        (25, [4, 3, 2, 1]),
        (15, [1, 2, 3, 4]),
        (14, [1, 3, 2, 4, 2]),
        (15, [3, 1, 2, 2, 3, 4]),
        (16, [3, 2, 1, 3, 3, 1, 4]),
        (16, [1] * 8),
        (15, [4] * 8),
        (31, [4, 1, 4, 2, 3, 4, 1, 2]),
        (2050, [1, 2, 3, 4]),
        (2111, [4, 3, 1, 2, 2, 3, 4, 1]),
    ]:
        lengths = [min(length, d.num_draft_tokens + 1) for length in lengths]
        n = len(lengths)
        m = sum(lengths)
        slots = list(range(n, 0, -1))

        def ints(a):
            return torch.tensor(a, dtype=torch.int32, device=dev)

        qsl = ints(list(accumulate(lengths, initial=0)))
        last = qsl[1:].long() - 1
        pos = ints([p for k in lengths for p in range(start, start + k)])
        ids = ints([s for s, k in zip(slots, lengths, strict=True) for _ in range(k)])
        args = dict(
            tokens_gpu=torch.randint(100, 10000, (m,), device=dev, dtype=torch.int32),
            positions_gpu=pos,
            slots_gpu=ids,
            target_hidden=torch.randn((m, runner.hc_hidden), device=dev, dtype=torch.bfloat16),
            seq_lens_gpu=pos,
            rows=m,
            num_seqs=n,
            qsl_gpu=qsl,
        )
        for buf in states:
            buf.normal_()
        initial = [x.clone() for x in states]
        out, h = d._forward_gpu(**args)
        ref = out[last]
        href = h[last]
        saved = [x.clone() for x in states]
        d._sample_batch_into_step(ref, 0, n)
        tokens = d.batch_draft_tokens_gpu[0, :n, 0].clone()
        for buf, prev in zip(states, initial, strict=True):
            buf.copy_(prev)
        tok, positions, row_slots, source, offsets, ends, req_slots, steps = d.batch_plan_arrays
        tok[:m] = args["tokens_gpu"].cpu().numpy()
        positions[:m] = pos.cpu().numpy()
        row_slots[:m] = ids.cpu().numpy()
        offsets[: n + 1] = qsl.cpu().numpy()
        ends[:n] = last.cpu().numpy()
        req_slots[:n] = slots
        steps[:n] = positions[ends[:n]]
        source[:m] = range(2 * m - 1, 0, -2)
        target = args["target_hidden"].new_full((2 * m, runner.hc_hidden), float("nan"))
        target[1::2] = args["target_hidden"].flip(0)
        d._stage_batch_inputs(target, m)
        assert torch.equal(d.batch_hidden_in_buf[:m], args["target_hidden"])
        d.batch_tail_hidden_buf.fill_(float("nan"))
        d.batch_out_2048_buf.fill_(float("nan"))
        d.batch_draft_tokens_gpu.fill_(-1)
        bucket = select_decode_bucket(n, 8)
        if n == 3 or (n, m) not in d.mtp_batch_front_graphs:
            d._run_batch_front(n, m, bucket)
            assert not d.batch_tail_hidden_buf[n:bucket].count_nonzero()
            if n == 3 and (n, m) in d.mtp_batch_front_graphs:
                assert all(torch.equal(x, y) for x, y in zip(states, saved, strict=True))
                assert torch.equal(tokens, d.batch_draft_tokens_gpu[0, :n, 0])
                for buf, prev in zip(states, initial, strict=True):
                    buf.copy_(prev)
                d.batch_tail_hidden_buf.fill_(float("nan"))
                d.batch_draft_tokens_gpu.fill_(-1)
        if (
            n in (2, 4, 8)
            or (n == 3 and d.num_draft_tokens <= 3)
            or (n in (5, 6) and d.num_draft_tokens <= 2)
        ):
            assert (n, m) in d.mtp_batch_front_graphs
        if (n, m) in d.mtp_batch_front_graphs:
            d.mtp_batch_front_graphs[n, m].replay()
            assert not d.batch_tail_hidden_buf[n:bucket].count_nonzero()
            assert not d.batch_draft_tokens_gpu[0, n:bucket].count_nonzero()
        got = d.batch_out_2048_buf[:n]
        h2 = d.batch_tail_hidden_buf[:n]
        identical = all(torch.equal(x, y) for x, y in zip(states, saved, strict=True))
        cos = min(
            float(torch.cosine_similarity(x.float(), y.float(), dim=1).min())
            for x, y in [(ref, got), (href, h2)]
        )
        matches = int((tokens == d.batch_draft_tokens_gpu[0, :n, 0]).sum())
        if runner.rank == 0:
            print(f"CHECK47 {start=} {n=} {m=} {identical=} {cos=} {matches=}", flush=True)
        if not (identical and cos > 0.999 and matches == n):
            failures.append((start, lengths, identical, cos, matches))
    assert not failures, failures


def main() -> None:
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    cfg = WorkerRuntimeConfig.from_env(
        {
            "ZSTEP_BACKEND": "sm120",
            "ZSTEP_SPEC_METHOD": "mtp",
            "ZSTEP_NUM_SPEC_TOKENS": os.environ.get("ZSTEP_NUM_SPEC_TOKENS", "3"),
            "ZSTEP_MAX_SPEC_BATCH_SIZE": "8",
            "ZSTEP_MAX_MODEL_LEN": "4096",
            "ZSTEP_DISABLE_VISION": "1",
            "ZSTEP_QWEN4_PLE_OFFLOAD": "on",
        }
    )
    geometry = SimpleNamespace(
        world_size=8, page_block_tokens=16, max_seqs=16, max_step_tokens=2048, max_pages_per_seq=256
    )
    runner = Qwen4StepRunner(
        model_dir=Path(os.environ["ZSTEP_QWEN38_MODEL_DIR"]),
        rank=rank,
        bridge=SimpleNamespace(superblock=SimpleNamespace(geometry=geometry)),
        dist_init_file=f"/tmp/mtp_check_{os.getppid()}",
        allreduce_name=f"mtp_check_{os.getppid()}",
        allreduce_blocks=32,
        allreduce_threads=512,
        num_kv_pages=1200,
        runtime_config=cfg,
    )
    try:
        check(runner)
    finally:
        runner.close()


if __name__ == "__main__":
    main()
