// Resource declarations shared by the FXC (cs_5_0) and DXC (SM 6.6) builds of every demo shader: the same
// source gets ordinary t#/u# registers in D3D11 and bindless ResourceDescriptorHeap lookups in D3D12.
#ifdef BINDLESS
cbuffer GpuSlots : register(b0, space1) { uint4 gSlot[4]; };   // heap indices: 0-7 SRVs, 8-15 UAVs
#define SRV(T, name, n) static T name = ResourceDescriptorHeap[gSlot[(n) / 4][(n) % 4]]
#define UAV(T, name, n) static T name = ResourceDescriptorHeap[gSlot[2 + (n) / 4][(n) % 4]]
#else
#define SRV(T, name, n) T name : register(t##n)
#define UAV(T, name, n) T name : register(u##n)
#endif
