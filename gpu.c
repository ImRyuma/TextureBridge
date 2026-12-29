/* Runs strokes.hlsl on the graphics card with Direct3D 11, that Windows has: nothing to install. Elsewhere there is no card, and strokes.c does it all.
   Everything answers 0 or NULL when something fails, and is called by one thread at once. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#define COBJMACROS
#include <initguid.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi.h>

typedef struct {
    ID3D11Buffer *buffer;
    ID3D11ShaderResourceView *read;
    ID3D11UnorderedAccessView *written;
} Slot;

static ID3D11Device *device;
static ID3D11DeviceContext *context;

/* The card with the most memory of its own, never one that Windows imitates. Gives that memory in megabytes. */
API int64_t gpu_open(void) {
    HMODULE dxgi = LoadLibraryExA("dxgi.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32), d3d = LoadLibraryExA("d3d11.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    HRESULT(WINAPI * make)(REFIID, void **) = dxgi ? (void *)GetProcAddress(dxgi, "CreateDXGIFactory1") : NULL;
    PFN_D3D11_CREATE_DEVICE create = d3d ? (PFN_D3D11_CREATE_DEVICE)GetProcAddress(d3d, "D3D11CreateDevice") : NULL;
    IDXGIFactory1 *factory = NULL;
    IDXGIAdapter1 *one = NULL, *best = NULL;
    SIZE_T most = 0;
    if (!make || !create || FAILED(make(&IID_IDXGIFactory1, (void **)&factory))) return 0;
    for (UINT i = 0; IDXGIFactory1_EnumAdapters1(factory, i, &one) == S_OK; i++) {
        DXGI_ADAPTER_DESC1 about;
        if (SUCCEEDED(IDXGIAdapter1_GetDesc1(one, &about)) && !(about.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && about.DedicatedVideoMemory > most) {
            if (best) IDXGIAdapter1_Release(best);
            best = one, most = about.DedicatedVideoMemory;
        } else
            IDXGIAdapter1_Release(one);
    }
    IDXGIFactory1_Release(factory);
    if (!best) return 0;
    D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
    HRESULT done = create((IDXGIAdapter *)best, D3D_DRIVER_TYPE_UNKNOWN, NULL, 0, &level, 1, D3D11_SDK_VERSION, &device, NULL, &context);
    IDXGIAdapter1_Release(best);
    if (FAILED(done)) return device = NULL, 0;
    IDXGIDevice *shared;
    if (SUCCEEDED(ID3D11Device_QueryInterface(device, &IID_IDXGIDevice, (void **)&shared))) IDXGIDevice_SetGPUThreadPriority(shared, -7), IDXGIDevice_Release(shared); /* games and the screen first */
    return (int64_t)(most >> 20);
}

API void *gpu_shader(const char *source, int64_t size, const char *entry) {
    HMODULE library = LoadLibraryExA("d3dcompiler_47.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    pD3DCompile compile = library ? (pD3DCompile)GetProcAddress(library, "D3DCompile") : NULL;
    ID3DBlob *code = NULL, *errors = NULL;
    ID3D11ComputeShader *shader = NULL;
    if (compile && SUCCEEDED(compile(source, (SIZE_T)size, NULL, NULL, NULL, entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_IEEE_STRICTNESS, 0, &code, &errors)))
        ID3D11Device_CreateComputeShader(device, ID3D10Blob_GetBufferPointer(code), ID3D10Blob_GetBufferSize(code), NULL, &shader);
    if (errors && !shader) OutputDebugStringA(ID3D10Blob_GetBufferPointer(errors));
    if (code) ID3D10Blob_Release(code);
    if (errors) ID3D10Blob_Release(errors);
    return shader;
}

API void gpu_free(Slot *slot) {
    if (!slot) return;
    if (slot->read) ID3D11ShaderResourceView_Release(slot->read);
    if (slot->written) ID3D11UnorderedAccessView_Release(slot->written);
    if (slot->buffer) ID3D11Buffer_Release(slot->buffer);
    free(slot);
}

/* `count` items of `stride` bytes: those of `data`, that shaders read, or without it a place where they write. */
API Slot *gpu_buffer(const void *data, int64_t count, int64_t stride) {
    if (count < 1 || count * stride > INT32_MAX) return NULL;
    D3D11_BUFFER_DESC about = {(UINT)(count * stride), data ? D3D11_USAGE_IMMUTABLE : D3D11_USAGE_DEFAULT, data ? D3D11_BIND_SHADER_RESOURCE : D3D11_BIND_UNORDERED_ACCESS, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, (UINT)stride};
    D3D11_SUBRESOURCE_DATA from = {data, 0, 0};
    Slot *slot = calloc(1, sizeof *slot);
    if (!slot) return NULL;
    HRESULT done = ID3D11Device_CreateBuffer(device, &about, data ? &from : NULL, &slot->buffer);
    if (SUCCEEDED(done)) done = data ? ID3D11Device_CreateShaderResourceView(device, (ID3D11Resource *)slot->buffer, NULL, &slot->read) : ID3D11Device_CreateUnorderedAccessView(device, (ID3D11Resource *)slot->buffer, NULL, &slot->written);
    if (SUCCEEDED(done)) return slot;
    gpu_free(slot);
    return NULL;
}

/* settings: `size` bytes, a multiple of 16 */
API int64_t gpu_run(ID3D11ComputeShader *shader, const void *settings, int64_t size, int64_t count, Slot **read, int64_t places, Slot **written, int64_t groups) {
    D3D11_BUFFER_DESC about = {(UINT)size, D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
    D3D11_SUBRESOURCE_DATA from = {settings, 0, 0};
    ID3D11Buffer *constants;
    ID3D11ShaderResourceView *reads[16] = {0}, *none[16] = {0};
    ID3D11UnorderedAccessView *writes[4] = {0}, *nowhere[4] = {0};
    if (count > 16 || places > 4 || groups < 1 || groups > 65535 || FAILED(ID3D11Device_CreateBuffer(device, &about, &from, &constants))) return 0;
    for (int64_t i = 0; i < count; i++) reads[i] = read[i] ? read[i]->read : NULL;
    for (int64_t i = 0; i < places; i++) writes[i] = written[i] ? written[i]->written : NULL;
    ID3D11DeviceContext_CSSetShader(context, shader, NULL, 0);
    ID3D11DeviceContext_CSSetConstantBuffers(context, 0, 1, &constants);
    ID3D11DeviceContext_CSSetShaderResources(context, 0, 16, reads);
    ID3D11DeviceContext_CSSetUnorderedAccessViews(context, 0, 4, writes, NULL);
    ID3D11DeviceContext_Dispatch(context, (UINT)groups, 1, 1);
    ID3D11DeviceContext_CSSetUnorderedAccessViews(context, 0, 4, nowhere, NULL);
    ID3D11DeviceContext_CSSetShaderResources(context, 0, 16, none);
    ID3D11DeviceContext_Flush(context); /* one at a time, so that the screen gets its turn */
    ID3D11Buffer_Release(constants);
    return ID3D11Device_GetDeviceRemovedReason(device) == S_OK;
}

/* The first `size` bytes of a place where shaders wrote. */
API int64_t gpu_read(Slot *slot, int64_t size, void *into) {
    D3D11_BUFFER_DESC about = {(UINT)size, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0, 0};
    D3D11_BOX box = {0, 0, 0, (UINT)size, 1, 1};
    D3D11_MAPPED_SUBRESOURCE found;
    ID3D11Buffer *copy;
    if (size < 1 || size > INT32_MAX || FAILED(ID3D11Device_CreateBuffer(device, &about, NULL, &copy))) return 0;
    ID3D11DeviceContext_CopySubresourceRegion(context, (ID3D11Resource *)copy, 0, 0, 0, 0, (ID3D11Resource *)slot->buffer, 0, &box);
    int is_done = SUCCEEDED(ID3D11DeviceContext_Map(context, (ID3D11Resource *)copy, 0, D3D11_MAP_READ, 0, &found));
    if (is_done) memcpy(into, found.pData, (size_t)size), ID3D11DeviceContext_Unmap(context, (ID3D11Resource *)copy, 0);
    ID3D11Buffer_Release(copy);
    return is_done && ID3D11Device_GetDeviceRemovedReason(device) == S_OK;
}
#else
__attribute__((visibility("default"))) int64_t gpu_open(void) { return 0; }
#endif
