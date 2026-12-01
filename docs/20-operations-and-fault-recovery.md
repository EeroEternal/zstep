# 20 — Operations, Fault Domains, Recovery & Soak Verification (`#106` P0-C)

This runbook documents the production lifecycle, health probes, fault domains, recovery procedure, Prometheus metrics, multi-tenant boundary, and soak release gate for `zstep serve`.

---

## 1. Probe State Machine & Load-Balancer Integration

`zstep serve` exposes four operational endpoints (optionally bound to a separate `--admin-listen` port):

| Engine Phase | `GET /livez` | `GET /health` | `GET /ready` | `POST /v1/chat/completions` |
| :--- | :---: | :---: | :---: | :--- |
| `Starting` (loading weights / capturing CUDA Graphs) | `200` | `503 {"status":"starting"}` | `503 {"status":"starting"}` | `503` |
| `Ready` (serving traffic) | `200` | `200 {"status":"ok"}` | `200 {"status":"ready"}` | `200` |
| `Draining` (after warmup) | `200` | `200 {"status":"draining"}` | `503 {"status":"draining"}` | `503` (new traffic rejected; in-flight completes) |
| `Faulted` (worker crash / abort / fatal step error) | `200` | `503 {"status":"faulted"}` | `503 {"status":"faulted"}` | `503 engine_faulted` (in-flight SSE receives error + `[DONE]`) |

**Recommended orchestrator wiring (Kubernetes / Nebula)**:
- **Readiness probe**: `GET /ready` — immediately removes the instance from traffic rotation during `Starting`, `Draining`, and `Faulted`.
- **Health / restart probe**: `GET /health` — stays `200` during post-warmup `Draining` so metrics scraping continues until in-flight requests finish, and flips to `503` on `Faulted` so the orchestrator can trigger a clean container restart.
- **Liveness probe**: `GET /livez` — confirms the Rust HTTP control plane event loop is responsive.

---

## 2. Fault Domains & Failure Behavior

| Fault Domain | Trigger Example | Control-Plane Behavior | Recovery Action |
| :--- | :--- | :--- | :--- |
| **Client disconnect / timeout** | Mid-stream SSE TCP close or client abort | Scheduler cancels the request, reclaims slot lease & KV pages on the next step boundary, increments `zstep:request_outcomes_total{outcome="cancelled"}`. Peers are unaffected. | Automatic; no operator action. |
| **Slow SSE client** | Consumer stalls reading stream | Bounded per-request SSE channel applies backpressure without blocking the Rust scheduler or GPU step loop. | Automatic; enforce client/gateway idle timeouts. |
| **Admission overload** | Waiting queue / slot capacity saturated | Rejects excess traffic with HTTP `429`/`503` and increments `zstep:request_outcomes_total{outcome="rejected_overloaded"}`. | Scale out replicas or tune concurrency limits. |
| **Worker process crash / GPU OOM / Xid / SHM watchdog timeout** | Rank exits non-zero, CUDA/SAIL hardware fault, or missed SHM heartbeat | Control plane transitions immediately to `Faulted`, signals abort across remaining worker ranks, terminates in-flight SSE streams with `engine_faulted` + `[DONE]`, and flips `/health` and `/ready` to `503`. **The instance never pretends to be healthy after a worker fault.** | Container/process restart (see §3). |

---

## 3. Graceful Drain & Restart Recovery

### Graceful Drain (Planned Maintenance / Rolling Upgrade)
1. Trigger drain via `POST /admin/drain` (or send `SIGTERM` to `zstep serve`):
   - `/ready` immediately returns `503 {"status":"draining"}` so upstream gateways stop routing new requests.
   - `/health` stays `200 {"status":"draining"}` so Prometheus/Nebula can continue scraping `/metrics`.
2. Wait until `zstep:num_requests_running == 0` and `zstep:num_requests_waiting == 0` (bounded by `--drain-timeout-secs`).
3. Confirm clean shutdown:
   - `zs-shm` RAII unlinks POSIX shared-memory segments on drop; verify no stale `zstep_*` entries remain in `/dev/shm`.
   - Verify GPU/PPU memory returns to baseline (`nvidia-smi` / `ppu-smi`).

### Recovery After `Faulted`
1. Capture the tail of `zstep serve` stderr/stdout and any `ZSTEP_EXEC_AUDIT_PATH` JSON (if enabled) before restarting.
2. Terminate the container/pod cleanly; if running bare-metal, verify no orphaned `zstep_worker.runtime_loop` processes or `/dev/shm/zstep_*` segments remain.
3. Restart `zstep serve` and wait for `GET /ready` → `200` before re-enabling traffic.

---

## 4. Key Prometheus Metrics (`GET /metrics`)

| Metric | Type | Healthy Idle Value | Alert / Watch Condition |
| :--- | :---: | :---: | :--- |
| `zstep:num_requests_running` | Gauge | `0` | Non-zero after all clients disconnect (possible slot leak). |
| `zstep:num_requests_waiting` | Gauge | `0` | Sustained growth indicates saturation or wedged worker. |
| `zstep:kv_cache_usage_perc` | Gauge | `0.0` | Non-zero when idle (KV page leak; note APC cached pages may remain allocated until eviction when `--enable-prefix-caching` is active). |
| `zstep:num_preemptions_total` | Counter | `0` | Rapid growth indicates KV capacity undersized for active concurrency/context. |
| `zstep:triton_recompilations_total` | Gauge | `0` | Any non-zero delta after warmup indicates unexpected dynamic shape specialization on the hot path. |
| `zstep:request_outcomes_total{outcome="failed"}` | Counter | `0` | Any increment warrants inspecting server/worker logs. |
| `zstep:time_to_first_token_seconds` / `zstep:time_per_output_token_seconds` | Histogram | — | Track SLO tail latency (`P95` / `P99`). |

---

## 5. Multi-Tenant & Prefix Cache (APC) Isolation Boundary

> [!IMPORTANT]
> **Single-Tenant Deployment Boundary**: When `--enable-prefix-caching` (APC) is enabled, KV prefix pages are currently shared across all requests routed to the same `zstep serve` instance without per-tenant cache namespaces.
>
> - For **strict multi-tenant isolation** (where cross-tenant timing side channels or shared prefix pages are disallowed), either deploy **dedicated engine instances per tenant** or disable prefix caching (`--no-enable-prefix-caching`).
> - Do not advertise multi-tenant cache isolation until tenant-scoped APC namespaces are explicitly implemented and verified.

---

## 6. Running the P0-C Soak Release Gate

Before promoting a release candidate on target GPU/PPU hardware, run `scripts/soak_test_serving.py` against a live `zstep serve` instance:

```bash
python3 scripts/soak_test_serving.py \
  --base-url http://127.0.0.1:8000 \
  --model deepseek-v4.1-flash \
  --duration-seconds 600 \
  --concurrency 16 \
  --disconnect-ratio 0.15 \
  --slow-client-ratio 0.10 \
  --long-prompt-ratio 0.25 \
  --apc-reuse-ratio 0.25 \
  --settle-seconds 5 \
  --out /tmp/zstep_soak_report.json
```

The harness exits `0` only if all P0-C gates pass:
- Zero unexpected request failures (intentional mid-stream disconnects are tracked separately),
- `/livez`, `/health`, and `/ready` all return `200` post-soak,
- `zstep:num_requests_running == 0` and `zstep:num_requests_waiting == 0` after the settle window,
- `zstep:kv_cache_usage_perc <= --max-idle-kv-usage` (pass `--max-idle-kv-usage 1.0` when APC intentionally retains warm prefix pages at idle),
- Zero runtime `zstep:triton_recompilations_total` delta and zero server `outcome="failed"` delta.
