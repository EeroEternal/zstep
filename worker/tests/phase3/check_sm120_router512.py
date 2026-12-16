"""Run the 512-expert router against an independent stable FP32 reference on SM120."""

import torch

from zstep_worker.kernels_sm120.qwen35_ops import _router_softmax512_topk10_and_shared_act_kernel


def main() -> None:
    torch.manual_seed(316)
    for rows in (1, 4, 8, 16, 32, 64):
        x = torch.randn((rows, 680), dtype=torch.bfloat16, device="cuda")
        ids = torch.empty((rows, 10), device="cuda", dtype=torch.int32)
        weights = torch.empty((rows, 10), device="cuda", dtype=torch.float32)
        gate = torch.empty(rows, device="cuda")
        inter = torch.empty((rows, 80), device="cuda", dtype=torch.bfloat16)
        for case in range(5):
            x.normal_()
            if case == 1:
                x[:, :512] = 0
            elif case == 2:
                x[:, :512:29] = 8
            elif case == 3:
                x[:, :512] = -500
                x[:, 511] = 500
            active = rows - int(case == 4)
            _router_softmax512_topk10_and_shared_act_kernel[(rows,)](
                x, ids, weights, gate, inter, x.stride(0), active, num_warps=8
            )
            probs = x[:active, :512].float().softmax(-1)
            ref_ids = torch.argsort(probs, descending=True, stable=True)[:, :10]
            values = probs.gather(1, ref_ids)
            assert torch.equal(ids[:active], ref_ids.int())
            torch.testing.assert_close(
                weights[:active], values / values.sum(-1, keepdim=True), atol=2e-7, rtol=1e-6
            )
            assert (ids[active:] == -1).all()
            for buf in (weights, gate, inter):
                assert torch.count_nonzero(buf[active:]) == 0
    print("Router parity: 30 cases passed")


if __name__ == "__main__":
    main()
