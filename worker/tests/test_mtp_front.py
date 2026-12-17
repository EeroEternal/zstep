from zstep_worker.kernels_sm120.mtp_front import front_batches


def test_tail_coverage():
    assert front_batches([2, 4, 8], 2, 4096) == [2, 4, 8, 3, 5, 6]
    assert front_batches([2, 4, 8], 3, 4096) == [2, 4, 8, 3]


def test_front_budget_preserves_existing_ranges():
    for cap in range(33):
        buckets = [n for n in (2, 4, 8, 10, 12, 16, 20, 24, 32) if n <= cap]
        for depth in range(1, 9):
            for limit in (1, 3, 8, 15, 24, 128, 4096):
                plans = front_batches(buckets, depth, limit)
                shapes = [(n, m) for n in plans for m in range(n, min(limit, n * (depth + 1)) + 1)]
                assert len(shapes) == len(set(shapes)) <= 64
                assert {n for n, _ in shapes} == set(plans)
                original = []
                cost = 0
                for n in buckets:
                    count = len(range(n, min(limit, n * (depth + 1)) + 1))
                    if not count or cost + count > 64:
                        break
                    cost += count
                    original.append(n)
                assert plans[:len(original)] == original
                assert max(plans, default=0) == max(original, default=0)
