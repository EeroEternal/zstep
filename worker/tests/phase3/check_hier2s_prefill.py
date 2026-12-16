# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Run with torchrun --standalone --nproc-per-node 8 on a dual-socket SM120 host."""

import os

import torch
import torch.distributed as dist

from zstep_worker.kernels_sm120.shm_allreduce import HostMappedShmAllReduce


def main() -> None:
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
    assert dist.get_world_size() == 8 and rank == dist.get_rank()
    x = torch.empty(4096 * 2560, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(x)
    comm = HostMappedShmAllReduce(
        name=f"hier2s_{os.environ['MASTER_PORT']}",
        rank=rank,
        world_size=8,
        capacity_elements=x.numel(),
        blocks=32,
        threads=512,
        exchange_group=dist.group.WORLD,
    )
    try:
        assert comm.dual_socket_hier
        torch.manual_seed(123)
        x.random_(-12, 13)
        # Integer terms and both socket subtotals remain exactly representable in BF16.
        expected = x * 8 + sum(range(8))
        x.add_(rank)
        # Alternate slot lengths and the two protocols inside a single replay.
        vectors = (
            1279,
            10240,
            2560,
            32,
            2560,
            1281,
            1280,
            1291,
            2560,
            32,
            5120,
            1279,
            20480,
            35,
            40959,
            2560,
            10240,
            7680,
            1599,
            5120,
            1280,
            1281,
            40960,
            40961,
            131071,
            131072,
            131073,
            1015 * 320,
            3009 * 320,
            4096 * 320,
            129 * 320,
            65535,
            65536,
            65537,
            65539,
            512 * 320,
            1536 * 320,
            2048 * 320 + 1,
            4096 * 320 - 1,
            2048 * 320,
            4086 * 320,
        )
        for _ in range(3):
            for n in vectors:
                out.fill_(float("nan"))
                comm.all_reduce(x[: 8 * n], output=out[: 8 * n])
                assert torch.equal(out[: 8 * n], expected[: 8 * n])
                assert torch.isnan(out[8 * n :]).all()
        outputs = [torch.empty_like(out[: 8 * n]) for n in vectors]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for dst in outputs:
                    x.add_(1)
                    comm.all_reduce(x[: dst.numel()], output=dst)
            for _ in range(10):
                graph.replay()
                for i, dst in enumerate(outputs, 1):
                    assert torch.equal(dst, expected[: dst.numel()] + 8 * i)
                x.sub_(len(vectors) - 1)
                expected.add_(8)
        stream.synchronize()

        terms = torch.randn((8, x.numel()), dtype=x.dtype, device=x.device)

        def socket_sum(first: int) -> torch.Tensor:
            total = terms[first].float()
            for offset in range(1, 4):
                total.add_(terms[first + offset])
            return total.bfloat16()

        reference = socket_sum(0) + socket_sum(4)
        for n in reversed(vectors):
            comm.all_reduce(terms[rank, : 8 * n], output=out[: 8 * n])
            assert torch.equal(out[: 8 * n], reference[: 8 * n])
        dist.barrier()
        if rank == 0:
            print("PASS40", len(vectors) * 4, len(vectors) * 10, flush=True)
    finally:
        comm.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
