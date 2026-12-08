// Copyright (c) 2026 zstep Contributors
// SPDX-License-Identifier: MIT
//
// Zero-aclnn / zero-torch_npu / zero-HCCL thin AscendCL (`aclrt` + `aclmdlRI`)
// C-ABI runtime shim. Dynamically resolves optional symbols (ACLGraph, HCCS IPC
// P2P, device attribute queries) from `libascendcl.so` via `dlsym` so a single
// AOT binary built against a baseline CANN version loads cleanly on older and
// newer production CANN installations alike.

#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <mutex>

namespace {

constexpr int32_t ZSTEP_ACL_SUCCESS = 0;
constexpr int32_t ZSTEP_ACL_ERR_REPEAT_INIT = 100002;
constexpr int32_t ZSTEP_ACL_ERR_UNSUPPORTED = -1001;

constexpr uint64_t ZSTEP_RT_CAP_ACLRT = 1ULL << 0;
constexpr uint64_t ZSTEP_RT_CAP_ACLGRAPH = 1ULL << 1;
constexpr uint64_t ZSTEP_RT_CAP_IPC_P2P = 1ULL << 2;
constexpr uint64_t ZSTEP_RT_CAP_DEVICE_INFO = 1ULL << 3;
constexpr uint64_t ZSTEP_RT_CAP_MEM_INFO = 1ULL << 4;

// CANN aclrtDevAttr values (stable across CANN 8.x/9.x)
constexpr int32_t ZSTEP_ACL_DEV_ATTR_AICORE_CORE_NUM = 101;
constexpr int32_t ZSTEP_ACL_DEV_ATTR_CUBE_CORE_NUM = 102;
constexpr int32_t ZSTEP_ACL_DEV_ATTR_VECTOR_CORE_NUM = 201;

// CANN aclrtMemAttr ACL_HBM_MEM
constexpr int32_t ZSTEP_ACL_HBM_MEM = 1;

// CANN IPC export/import flags (Atlas A3 HCCS P2P)
constexpr uint64_t ZSTEP_IPC_EXPORT_DISABLE_PID = 1ULL;
constexpr uint64_t ZSTEP_IPC_IMPORT_ENABLE_PEER = 1ULL;

using FnAclInit = int32_t (*)(const char*);
using FnAclFinalize = int32_t (*)();
using FnGetDeviceCount = int32_t (*)(uint32_t*);
using FnSetDevice = int32_t (*)(int32_t);
using FnGetDevice = int32_t (*)(int32_t*);
using FnResetDevice = int32_t (*)(int32_t);
using FnGetSocName = const char* (*)();
using FnGetDeviceInfo = int32_t (*)(uint32_t, int32_t, int64_t*);
using FnGetMemInfo = int32_t (*)(int32_t, size_t*, size_t*);
using FnMalloc = int32_t (*)(void**, size_t, int32_t);
using FnFree = int32_t (*)(void*);
using FnMallocHost = int32_t (*)(void**, size_t);
using FnFreeHost = int32_t (*)(void*);
using FnMemcpy = int32_t (*)(void*, size_t, const void*, size_t, int32_t);
using FnMemcpyAsync = int32_t (*)(void*, size_t, const void*, size_t, int32_t, void*);
using FnMemset = int32_t (*)(void*, size_t, int32_t, size_t);
using FnMemsetAsync = int32_t (*)(void*, size_t, int32_t, size_t, void*);
using FnCreateStream = int32_t (*)(void**);
using FnDestroyStream = int32_t (*)(void*);
using FnSyncStream = int32_t (*)(void*);
using FnCreateEvent = int32_t (*)(void**);
using FnDestroyEvent = int32_t (*)(void*);
using FnRecordEvent = int32_t (*)(void*, void*);
using FnStreamWaitEvent = int32_t (*)(void*, void*);
using FnSyncEvent = int32_t (*)(void*);
using FnEventElapsed = int32_t (*)(float*, void*, void*);
using FnGraphCaptureBegin = int32_t (*)(void*, int32_t);
using FnGraphCaptureEnd = int32_t (*)(void*, void**);
using FnGraphExecuteAsync = int32_t (*)(void*, void*);
using FnGraphDestroy = int32_t (*)(void*);
using FnCanAccessPeer = int32_t (*)(int32_t*, int32_t, int32_t);
using FnEnablePeerAccess = int32_t (*)(int32_t, uint32_t);
using FnIpcExport = int32_t (*)(void*, size_t, char*, size_t, uint64_t);
using FnIpcImport = int32_t (*)(void**, const char*, uint64_t);
using FnIpcClose = int32_t (*)(const char*);

struct AclRtTable {
    void* handle = nullptr;
    bool loaded = false;
    uint64_t caps = 0;

    FnAclInit aclInit = nullptr;
    FnAclFinalize aclFinalize = nullptr;
    FnGetDeviceCount getDeviceCount = nullptr;
    FnSetDevice setDevice = nullptr;
    FnGetDevice getDevice = nullptr;
    FnResetDevice resetDevice = nullptr;
    FnGetSocName getSocName = nullptr;
    FnGetDeviceInfo getDeviceInfo = nullptr;
    FnGetMemInfo getMemInfo = nullptr;
    FnMalloc mallocDev = nullptr;
    FnFree freeDev = nullptr;
    FnMallocHost mallocHost = nullptr;
    FnFreeHost freeHost = nullptr;
    FnMemcpy memcpySync = nullptr;
    FnMemcpyAsync memcpyAsync = nullptr;
    FnMemset memsetSync = nullptr;
    FnMemsetAsync memsetAsync = nullptr;
    FnCreateStream createStream = nullptr;
    FnDestroyStream destroyStream = nullptr;
    FnSyncStream syncStream = nullptr;
    FnCreateEvent createEvent = nullptr;
    FnDestroyEvent destroyEvent = nullptr;
    FnRecordEvent recordEvent = nullptr;
    FnStreamWaitEvent streamWaitEvent = nullptr;
    FnSyncEvent syncEvent = nullptr;
    FnEventElapsed eventElapsed = nullptr;
    FnGraphCaptureBegin graphCaptureBegin = nullptr;
    FnGraphCaptureEnd graphCaptureEnd = nullptr;
    FnGraphExecuteAsync graphExecuteAsync = nullptr;
    FnGraphDestroy graphDestroy = nullptr;
    FnCanAccessPeer canAccessPeer = nullptr;
    FnEnablePeerAccess enablePeerAccess = nullptr;
    FnIpcExport ipcExport = nullptr;
    FnIpcImport ipcImport = nullptr;
    FnIpcClose ipcClose = nullptr;
};

std::mutex g_rt_mu;
AclRtTable g_rt;
int32_t g_init_refcount = 0;
bool g_acl_initialized = false;
bool g_owned_acl_init = false;

template <typename T>
T resolve_sym(void* handle, const char* name)
{
    void* sym = dlsym(handle, name);
    if (sym == nullptr) {
        sym = dlsym(RTLD_DEFAULT, name);
    }
    return reinterpret_cast<T>(sym);
}

AclRtTable& ensure_loaded()
{
    if (g_rt.loaded) {
        return g_rt;
    }
    std::lock_guard<std::mutex> lock(g_rt_mu);
    if (g_rt.loaded) {
        return g_rt;
    }
    void* h = dlopen("libascendcl.so", RTLD_LAZY | RTLD_GLOBAL | RTLD_NOLOAD);
    if (h == nullptr) {
        h = dlopen("libascendcl.so", RTLD_LAZY | RTLD_GLOBAL);
    }
    g_rt.handle = h;
    if (h != nullptr) {
        g_rt.aclInit = resolve_sym<FnAclInit>(h, "aclInit");
        g_rt.aclFinalize = resolve_sym<FnAclFinalize>(h, "aclFinalize");
        g_rt.getDeviceCount = resolve_sym<FnGetDeviceCount>(h, "aclrtGetDeviceCount");
        g_rt.setDevice = resolve_sym<FnSetDevice>(h, "aclrtSetDevice");
        g_rt.getDevice = resolve_sym<FnGetDevice>(h, "aclrtGetDevice");
        g_rt.resetDevice = resolve_sym<FnResetDevice>(h, "aclrtResetDevice");
        g_rt.getSocName = resolve_sym<FnGetSocName>(h, "aclrtGetSocName");
        g_rt.getDeviceInfo = resolve_sym<FnGetDeviceInfo>(h, "aclrtGetDeviceInfo");
        g_rt.getMemInfo = resolve_sym<FnGetMemInfo>(h, "aclrtGetMemInfo");
        g_rt.mallocDev = resolve_sym<FnMalloc>(h, "aclrtMalloc");
        g_rt.freeDev = resolve_sym<FnFree>(h, "aclrtFree");
        g_rt.mallocHost = resolve_sym<FnMallocHost>(h, "aclrtMallocHost");
        g_rt.freeHost = resolve_sym<FnFreeHost>(h, "aclrtFreeHost");
        g_rt.memcpySync = resolve_sym<FnMemcpy>(h, "aclrtMemcpy");
        g_rt.memcpyAsync = resolve_sym<FnMemcpyAsync>(h, "aclrtMemcpyAsync");
        g_rt.memsetSync = resolve_sym<FnMemset>(h, "aclrtMemset");
        g_rt.memsetAsync = resolve_sym<FnMemsetAsync>(h, "aclrtMemsetAsync");
        g_rt.createStream = resolve_sym<FnCreateStream>(h, "aclrtCreateStream");
        g_rt.destroyStream = resolve_sym<FnDestroyStream>(h, "aclrtDestroyStream");
        g_rt.syncStream = resolve_sym<FnSyncStream>(h, "aclrtSynchronizeStream");
        g_rt.createEvent = resolve_sym<FnCreateEvent>(h, "aclrtCreateEvent");
        g_rt.destroyEvent = resolve_sym<FnDestroyEvent>(h, "aclrtDestroyEvent");
        g_rt.recordEvent = resolve_sym<FnRecordEvent>(h, "aclrtRecordEvent");
        g_rt.streamWaitEvent = resolve_sym<FnStreamWaitEvent>(h, "aclrtStreamWaitEvent");
        g_rt.syncEvent = resolve_sym<FnSyncEvent>(h, "aclrtSynchronizeEvent");
        g_rt.eventElapsed = resolve_sym<FnEventElapsed>(h, "aclrtEventElapsedTime");
        g_rt.graphCaptureBegin = resolve_sym<FnGraphCaptureBegin>(h, "aclmdlRICaptureBegin");
        g_rt.graphCaptureEnd = resolve_sym<FnGraphCaptureEnd>(h, "aclmdlRICaptureEnd");
        g_rt.graphExecuteAsync = resolve_sym<FnGraphExecuteAsync>(h, "aclmdlRIExecuteAsync");
        g_rt.graphDestroy = resolve_sym<FnGraphDestroy>(h, "aclmdlRIDestroy");
        g_rt.canAccessPeer = resolve_sym<FnCanAccessPeer>(h, "aclrtDeviceCanAccessPeer");
        g_rt.enablePeerAccess = resolve_sym<FnEnablePeerAccess>(h, "aclrtDeviceEnablePeerAccess");
        g_rt.ipcExport = resolve_sym<FnIpcExport>(h, "aclrtIpcMemGetExportKey");
        g_rt.ipcImport = resolve_sym<FnIpcImport>(h, "aclrtIpcMemImportByKey");
        g_rt.ipcClose = resolve_sym<FnIpcClose>(h, "aclrtIpcMemClose");

        uint64_t caps = 0;
        if (g_rt.aclInit && g_rt.setDevice && g_rt.mallocDev && g_rt.freeDev && g_rt.createStream) {
            caps |= ZSTEP_RT_CAP_ACLRT;
        }
        if (g_rt.graphCaptureBegin && g_rt.graphCaptureEnd && g_rt.graphExecuteAsync && g_rt.graphDestroy) {
            caps |= ZSTEP_RT_CAP_ACLGRAPH;
        }
        if (g_rt.canAccessPeer && g_rt.enablePeerAccess && g_rt.ipcExport && g_rt.ipcImport && g_rt.ipcClose) {
            caps |= ZSTEP_RT_CAP_IPC_P2P;
        }
        if (g_rt.getDeviceInfo) {
            caps |= ZSTEP_RT_CAP_DEVICE_INFO;
        }
        if (g_rt.getMemInfo) {
            caps |= ZSTEP_RT_CAP_MEM_INFO;
        }
        g_rt.caps = caps;
    }
    g_rt.loaded = true;
    return g_rt;
}

} // namespace

extern "C" {

int32_t zstep_rt_probe_caps(uint64_t* out_mask)
{
    if (out_mask == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    AclRtTable& rt = ensure_loaded();
    *out_mask = rt.caps;
    return (rt.caps & ZSTEP_RT_CAP_ACLRT) ? ZSTEP_ACL_SUCCESS : ZSTEP_ACL_ERR_UNSUPPORTED;
}

int32_t zstep_rt_init_with_config(const char* config_path)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.aclInit) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    std::lock_guard<std::mutex> lock(g_rt_mu);
    if (!g_acl_initialized) {
        const char* cfg = (config_path != nullptr && config_path[0] != '\0') ? config_path : nullptr;
        int32_t rc = rt.aclInit(cfg);
        if (rc == ZSTEP_ACL_SUCCESS) {
            g_acl_initialized = true;
            g_owned_acl_init = true;
        } else if (rc == ZSTEP_ACL_ERR_REPEAT_INIT) {
            g_acl_initialized = true;
            g_owned_acl_init = false;
        } else {
            return rc;
        }
    }
    ++g_init_refcount;
    return ZSTEP_ACL_SUCCESS;
}

int32_t zstep_rt_init()
{
    return zstep_rt_init_with_config(nullptr);
}

int32_t zstep_rt_finalize()
{
    std::lock_guard<std::mutex> lock(g_rt_mu);
    if (g_init_refcount > 0) {
        --g_init_refcount;
    }
    // Intentionally keep `aclInit` alive for the process lifetime: CANN treats
    // `aclFinalize()` as process-terminal and rejects later `aclInit()` calls
    // (including subsequent `torch_npu` initialization in the same process).
    return ZSTEP_ACL_SUCCESS;
}

int32_t zstep_rt_process_finalize()
{
    AclRtTable& rt = ensure_loaded();
    std::lock_guard<std::mutex> lock(g_rt_mu);
    g_init_refcount = 0;
    if (g_acl_initialized && g_owned_acl_init && rt.aclFinalize) {
        g_acl_initialized = false;
        g_owned_acl_init = false;
        return rt.aclFinalize();
    }
    return ZSTEP_ACL_SUCCESS;
}

int32_t zstep_rt_get_device_count(uint32_t* count)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.getDeviceCount || count == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.getDeviceCount(count);
}

int32_t zstep_rt_set_device(int32_t dev_id)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.setDevice) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.setDevice(dev_id);
}

int32_t zstep_rt_get_device(int32_t* dev_id)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.getDevice || dev_id == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.getDevice(dev_id);
}

int32_t zstep_rt_reset_device(int32_t dev_id)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.resetDevice) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.resetDevice(dev_id);
}

int32_t zstep_rt_get_soc_name(char* out_buf, int32_t buf_len)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.getSocName || out_buf == nullptr || buf_len <= 1) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    const char* name = rt.getSocName();
    if (name == nullptr) {
        out_buf[0] = '\0';
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    size_t n = std::strlen(name);
    size_t max_copy = static_cast<size_t>(buf_len - 1);
    if (n > max_copy) {
        n = max_copy;
    }
    std::memcpy(out_buf, name, n);
    out_buf[n] = '\0';
    return ZSTEP_ACL_SUCCESS;
}

int32_t zstep_rt_get_core_counts(int32_t dev_id, int32_t* aic_cores, int32_t* aiv_cores)
{
    AclRtTable& rt = ensure_loaded();
    if (aic_cores == nullptr || aiv_cores == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    int64_t aic = 0;
    int64_t aiv = 0;
    if (rt.getDeviceInfo) {
        if (rt.getDeviceInfo(static_cast<uint32_t>(dev_id), ZSTEP_ACL_DEV_ATTR_CUBE_CORE_NUM, &aic) != ZSTEP_ACL_SUCCESS
            || aic <= 0) {
            rt.getDeviceInfo(static_cast<uint32_t>(dev_id), ZSTEP_ACL_DEV_ATTR_AICORE_CORE_NUM, &aic);
        }
        rt.getDeviceInfo(static_cast<uint32_t>(dev_id), ZSTEP_ACL_DEV_ATTR_VECTOR_CORE_NUM, &aiv);
    }
    if (aiv <= 0 && aic > 0) {
        aiv = aic * 2;
    }
    if (aic <= 0 && aiv > 0) {
        aic = aiv / 2;
    }
    *aic_cores = static_cast<int32_t>(aic);
    *aiv_cores = static_cast<int32_t>(aiv);
    return (aic > 0 || aiv > 0) ? ZSTEP_ACL_SUCCESS : ZSTEP_ACL_ERR_UNSUPPORTED;
}

int32_t zstep_rt_get_mem_info(uint64_t* free_bytes, uint64_t* total_bytes)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.getMemInfo || free_bytes == nullptr || total_bytes == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    size_t f = 0;
    size_t t = 0;
    int32_t rc = rt.getMemInfo(ZSTEP_ACL_HBM_MEM, &f, &t);
    if (rc == ZSTEP_ACL_SUCCESS) {
        *free_bytes = static_cast<uint64_t>(f);
        *total_bytes = static_cast<uint64_t>(t);
    }
    return rc;
}

int32_t zstep_rt_malloc(void** ptr, size_t size, int32_t policy)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.mallocDev || ptr == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.mallocDev(ptr, size > 0 ? size : 32, policy);
}

int32_t zstep_rt_free(void* ptr)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.freeDev || ptr == nullptr) {
        return ZSTEP_ACL_SUCCESS;
    }
    return rt.freeDev(ptr);
}

int32_t zstep_rt_malloc_host(void** ptr, size_t size)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.mallocHost || ptr == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.mallocHost(ptr, size > 0 ? size : 32);
}

int32_t zstep_rt_free_host(void* ptr)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.freeHost || ptr == nullptr) {
        return ZSTEP_ACL_SUCCESS;
    }
    return rt.freeHost(ptr);
}

int32_t zstep_rt_memcpy(void* dst, size_t dst_max, const void* src, size_t count, int32_t kind)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.memcpySync) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    if (count == 0) {
        return ZSTEP_ACL_SUCCESS;
    }
    return rt.memcpySync(dst, dst_max, src, count, kind);
}

int32_t zstep_rt_memcpy_async(
    void* dst, size_t dst_max, const void* src, size_t count, int32_t kind, void* stream)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.memcpyAsync) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    if (count == 0) {
        return ZSTEP_ACL_SUCCESS;
    }
    return rt.memcpyAsync(dst, dst_max, src, count, kind, stream);
}

int32_t zstep_rt_memset_async(
    void* dst, size_t dst_max, int32_t value, size_t count, void* stream)
{
    AclRtTable& rt = ensure_loaded();
    if (count == 0) {
        return ZSTEP_ACL_SUCCESS;
    }
    if (rt.memsetAsync) {
        return rt.memsetAsync(dst, dst_max, value, count, stream);
    }
    if (rt.memsetSync) {
        return rt.memsetSync(dst, dst_max, value, count);
    }
    return ZSTEP_ACL_ERR_UNSUPPORTED;
}

int32_t zstep_rt_stream_create(void** stream)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.createStream || stream == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.createStream(stream);
}

int32_t zstep_rt_stream_destroy(void* stream)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.destroyStream || stream == nullptr) {
        return ZSTEP_ACL_SUCCESS;
    }
    return rt.destroyStream(stream);
}

int32_t zstep_rt_stream_sync(void* stream)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.syncStream) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.syncStream(stream);
}

int32_t zstep_rt_event_create(void** event)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.createEvent || event == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.createEvent(event);
}

int32_t zstep_rt_event_destroy(void* event)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.destroyEvent || event == nullptr) {
        return ZSTEP_ACL_SUCCESS;
    }
    return rt.destroyEvent(event);
}

int32_t zstep_rt_event_record(void* event, void* stream)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.recordEvent) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.recordEvent(event, stream);
}

int32_t zstep_rt_stream_wait_event(void* stream, void* event)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.streamWaitEvent) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.streamWaitEvent(stream, event);
}

int32_t zstep_rt_event_sync(void* event)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.syncEvent) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.syncEvent(event);
}

int32_t zstep_rt_event_elapsed_ms(float* ms, void* start_ev, void* end_ev)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.eventElapsed || ms == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.eventElapsed(ms, start_ev, end_ev);
}

int32_t zstep_rt_graph_capture_begin(void* stream, int32_t mode)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.graphCaptureBegin) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.graphCaptureBegin(stream, mode);
}

int32_t zstep_rt_graph_capture_end(void* stream, void** out_graph)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.graphCaptureEnd || out_graph == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.graphCaptureEnd(stream, out_graph);
}

int32_t zstep_rt_graph_replay(void* graph, void* stream)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.graphExecuteAsync || graph == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.graphExecuteAsync(graph, stream);
}

int32_t zstep_rt_graph_destroy(void* graph)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.graphDestroy || graph == nullptr) {
        return ZSTEP_ACL_SUCCESS;
    }
    return rt.graphDestroy(graph);
}

int32_t zstep_rt_can_access_peer(int32_t dev_id, int32_t peer_dev_id, int32_t* can_access)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.canAccessPeer || can_access == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.canAccessPeer(can_access, dev_id, peer_dev_id);
}

int32_t zstep_rt_enable_peer_access(int32_t peer_dev_id)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.enablePeerAccess) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.enablePeerAccess(peer_dev_id, 0U);
}

int32_t zstep_rt_ipc_export(void* ptr, size_t size, char* key_out, size_t key_len)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.ipcExport || ptr == nullptr || key_out == nullptr || key_len == 0) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.ipcExport(ptr, size, key_out, key_len, ZSTEP_IPC_EXPORT_DISABLE_PID);
}

int32_t zstep_rt_ipc_import(const char* key, void** ptr_out)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.ipcImport || key == nullptr || ptr_out == nullptr) {
        return ZSTEP_ACL_ERR_UNSUPPORTED;
    }
    return rt.ipcImport(ptr_out, key, ZSTEP_IPC_IMPORT_ENABLE_PEER);
}

int32_t zstep_rt_ipc_close(const char* key)
{
    AclRtTable& rt = ensure_loaded();
    if (!rt.ipcClose || key == nullptr) {
        return ZSTEP_ACL_SUCCESS;
    }
    return rt.ipcClose(key);
}

} // extern "C"
