#include "volume.hpp"
#include "camera.hpp"
#include "sample_method.hpp"
#include "GUI.hpp"
#include <chrono>
#include <random>
#include <iomanip>
#include <cstdlib>
#include <sstream>
#include <curand_kernel.h>

#include "renderResources.cuh"
#include "radiancePredict.cuh"

// SkyBox is defined in render.cuh; declare here for device-side fallback.
__device__ float3 SkyBox(float3 dir);

// Device globals defined in render.cuh (declare here to reuse in validation kernels).
extern __device__ int randNum;
extern __device__ float maxDensity;
extern __device__ float tr_scale;

__device__ int HashLocal(int a)
{
    a = (a ^ 61) ^ (a >> 16);
    a = a + (a << 3);
    a = a ^ (a >> 4);
    a = a * 0x27d4eb2d;
    a = a ^ (a >> 15);
    return a;
}

__device__ void InitRandLocal(curandState* seed)
{
    int threadId_2D = threadIdx.x + threadIdx.y * blockDim.x;
    int blockId_2D = blockIdx.x + blockIdx.y * gridDim.x;
    int i = threadId_2D + (blockDim.x * blockDim.y) * blockId_2D;
    curand_init(randNum + HashLocal(i), 0, 0, seed);
}

__device__ float RandLocal(curandState* seed)
{
    return curand_uniform(seed);
}

__device__ float DensityLocal(float3 pos)
{
    float3 uv = pos + 0.5f;
    return tex3D<float>(_DensityVolume, uv.z, uv.y, uv.x);
}

__device__ float TrLocal(curandState* seed, float3 pos, float3 dir, float dis, float alpha = 1.0f)
{
    float SMax = maxDensity * alpha;
    float tr = 1.0f;
    float t = 0.0f;
    int loop_num = 0;
    while (loop_num++ < 10000 && tr > 0.5f)
    {
        float rk = RandLocal(seed);
        t -= logf(1.0f - rk) / SMax * tr_scale;
        if (t > dis)
            break;

        float density = DensityLocal(pos + (dir * t));
        float S = density * alpha;
        tr *= 1.0f - max(0.0f, S / SMax);
        if (density < 0.0f)
            t -= density;
    }
    while (loop_num++ < 10000 && tr > 0.001f)
    {
        float rk = RandLocal(seed);
        t -= logf(1.0f - rk) / SMax * tr_scale;
        if (t > dis)
            break;

        float density = DensityLocal(pos + (dir * t));
        float S = density * alpha;
        if (RandLocal(seed) < max(0.0f, S / SMax))
        {
            tr = 0.0f;
            break;
        }
        if (density < 0.0f)
            t -= density;
    }
    return tr;
}

__device__ bool DeterminateNextVertexLocal(curandState* seed, float alpha, float g, float3 pos, float3 dir, float dis, float3* nextPos, float3* nextDir)
{
    float SMax = maxDensity * alpha;
    float t = 0.0f;
    int loop_num = 0;
    while (loop_num++ < 10000)
    {
        float rk = RandLocal(seed);
        t -= logf(1.0f - rk) / SMax;

        if (t > dis)
        {
            *nextPos = { 0, 0, 0 };
            *nextDir = { 0, 0, 0 };
            return false;
        }
        rk = RandLocal(seed);
        float density = DensityLocal(pos + (dir * t));
        float S = density * alpha;
        if (S / SMax > rk)
            break;
        if (density < 0.0f)
            t -= density;
    }

    *nextDir = SampleHenyeyGreenstein(RandLocal(seed), RandLocal(seed), dir, g);
    *nextPos = (dir * t) + pos;
    return true;
}

__device__ float4 GetSamplePointLocal(curandState* seed, float3 ori, float3 dir, float alpha = 1.0f)
{
    dir = normalize(dir);
    float3 res = { 0, 0, 0 };
    float t = 0.0f;
    float dis = RayBoxOffset(ori, dir);
    if (dis < 0.0f)
        return make_float4(res, t);

    float3 samplePosition = ori + dir * dis;
    float3 rayDirection = dir;

    float max_dis = RayBoxDistance(samplePosition, dir);
    float3 p0, p1;
    bool in_volume = DeterminateNextVertexLocal(seed, alpha, 0.0f, samplePosition, rayDirection, max_dis, &p0, &p1);
    if (in_volume)
    {
        res = p0;
        t = 1.0f;
    }
    return make_float4(res, t);
}

float hash1()
{
    return static_cast <float> (rand()) / static_cast <float> (RAND_MAX);
}
class DisneyDescriptor
{
public:

    class Layer
    {
    public:
        const static size_t SIZE_X = 5;
        const static size_t SIZE_Y = 5;
        const static size_t SIZE_Z = 9;
        const static size_t LAYER_SIZE = SIZE_Z * SIZE_Y * SIZE_X;

        /**
         * sampled from SIZE_Z × SIZE_Y × SIZE_X grid in an axis-aligned box
         * with [−1, −1, −1] and [1, 1, 3] being two opposing corners.
         */
         //uint8_t density[LAYER_SIZE];
        float density[LAYER_SIZE];
    };

    const static size_t LAYERS_CNT = 10;

    /**
     * Each layer's support is 2x bigger than the previous.
     */
    Layer layers[LAYERS_CNT];
    float Gamma = 0.0f;
    float Radiance = 0.0f;
};

// MRPNN input layout constants (aligned with RadiancePredict).
static constexpr int kMrpnnPC = 192;

// MRPNN sample metadata (minimal fields needed to build RadiancePredict inputs).
struct MRPSample
{
    float3 Position;
    float3 ViewDir;
    float3 LightDir;
    float Alpha;
    float g;
    int active;
};

// MRPNN input record: three 192-D branches + global conditions.
struct MRPNNInputRecord
{
    float X_Val[kMrpnnPC];
    float X_Val_Sub[kMrpnnPC];
    float X_Val_Hg[kMrpnnPC];
    float3 pos;
    float3 viewDir;
    float3 lightDir;
    float alpha;
    int active;
    float g;
    float gamma;
    float scatter[3];
};

DisneyDescriptor GetDisneyDesc(VolumeRender& volume, float3 uv, float3 v, float3 s, float alpha, float descSizeAtLevel0) {

    DisneyDescriptor descriptor;
    v = normalize(v);
    const float3 eZ = normalize(s);
    const float3 eX = normalize(cross(eZ, v));
    const float3 eY = cross(eX, eZ);
    descriptor.Gamma = acos(dot(v, eZ));

    const float3 origin = uv;

    // 0.5f so that [−1, −1, −1] and [1, 1, 3] are in two opposing corners
    float scale = 0.5f * descSizeAtLevel0;
    // -1 because there are two sample points between 0 and 1.
    float mipmapLevel = 0;

    for (size_t layerId = 0; layerId < DisneyDescriptor::LAYERS_CNT; layerId++)
    {
        float currentmipmapLevel = max(min(mipmapLevel - 1.0f, 9.0f), 0.0f); //-2都去到2x2了采样没意义，-1就到1x1了
        uint32_t sampleId = 0;
        for (int z = -2; z <= 6; z++)
        {
            for (int y = -2; y <= 2; y++)
            {
                for (int x = -2; x <= 2; x++)
                {
                    float3 offset = (eX * x + eY * y + eZ * z) * scale;
                    const float3 pos = origin + offset;

                    float density = volume.DensityAtUV(int(currentmipmapLevel + 0.001f), pos);

                    descriptor.layers[layerId].density[sampleId] = density * alpha / 64.0f;
                    sampleId++;
                }
            }
        }
        scale *= 2;
        mipmapLevel++;
    }

    return descriptor;
}

class SamplePoint
{
public:
    float3 Position;
    float3 ViewDir;
    float3 LightDir;
    float Alpha;
    float g;

    SamplePoint(float3 p, float3 v, float3 l, float a, float g_)
    {
        Position = p;
        ViewDir = v;
        LightDir = l;
        Alpha = a;
        g = g_;
    }
};

float3 hash31sphere()
{
    float3 Rands = float3{ hash1(),hash1() ,hash1() };
    float theta = 2 * 3.14159265358979 * Rands.x;
    float phi = acos(2 * Rands.y - 1.0);//-pi pi
    float3 fp = float3{ cos(theta) * sin(phi),sin(theta) * sin(phi),cos(phi) };
    return normalize(fp);
}
float3 hash3box(float scale = 0.01)
{
    float3 Rands = hash31sphere() * cbrt(hash1());
    return Rands * scale;
}
float RayBoxOffset_(float3 p, float3 dir)
{
    dir = inv(dir);
    float3 bmax = { 0.4999f, 0.4999f, 0.4999f };
    float3 to_axil_dis = -p * dir;
    float3 axil_to_face_dis = bmax * dir;

    float3 dis0 = to_axil_dis + axil_to_face_dis;
    float3 dis1 = to_axil_dis - axil_to_face_dis;

    float3 tmin = min(dis0, dis1);
    float3 tmax = max(dis0, dis1);

    float tmi = max(tmin.x, max(tmin.y, tmin.z));
    float tma = min(tmax.x, min(tmax.y, tmax.z));

    return tma >= tmi ? max(tmi, 0.0f) : -1;
}
float RayBoxDistance_(float3 p, float3 dir)
{
    dir = inv(dir);
    float3 bmax = { 0.5f, 0.5f, 0.5f };
    float3 to_axil_dis = -p * dir;
    float3 axil_to_face_dis = bmax * dir;

    float3 dis0 = to_axil_dis + axil_to_face_dis;
    float3 dis1 = to_axil_dis - axil_to_face_dis;

    float3 tmax = max(dis0, dis1);

    float tma = min(tmax.x, min(tmax.y, tmax.z));

    return tma;
}
bool DeterminateNextVertex(VolumeRender& CurrentVolume, float alpha, float g, float3 pos, float3 dir, float dis, float3* nextPos, float3* nextDir)
{
    float SMax = CurrentVolume.max_density * alpha;
    float t = 0;
    int loop_num = 0;
    while (loop_num++ < 10000)
    {
        float rk = hash1();
        t -= log(1 - rk) / SMax;

        if (t > dis)
        {
            *nextPos = { 0, 0, 0 };
            *nextDir = { 0, 0, 0 };
            return false;
        }
        else
        {
            rk = hash1();
            float density = CurrentVolume.DensityAtPosition(0, pos + (dir * t));
            float S = density * alpha;
            if (S / SMax > rk)
            {
                break;
            }
            if (density < 0)
            {
                t -= density;
            }
        }
    }
    *nextDir = SampleHenyeyGreenstein(hash1(), hash1(), dir, g);
    *nextPos = (dir * t) + pos;
    return true;
}
void MeanFreePathSample(VolumeRender& CurrentVolume, vector<SamplePoint>& Samples, float3 ori, float3 dir, float3 lightDir, int maxcount, float alpha, float g)
{
    dir = normalize(dir);
    lightDir = normalize(lightDir);

    float dis = RayBoxOffset_(ori, dir);
    if (dis < 0)
    {
        return;
    }
    {
        float3 samplePosition = ori + dir * dis;
        float3 rayDirection = dir;
        for (int i = 0; i < 4; i++)
        {
            float3 nextPos, nextDir;
            float dis = RayBoxDistance_(samplePosition, rayDirection);
            bool in_volume = DeterminateNextVertex(CurrentVolume, alpha, g, samplePosition, rayDirection, dis, &nextPos, &nextDir);

            if (!in_volume || Samples.size() >= maxcount)
            {
                return;
            }
            if (i == 0 || dot(samplePosition - nextPos, samplePosition - nextPos) > 1.0 / 64.0 || hash1() > 0.9)
            {
                Samples.push_back(SamplePoint(hash1() > 0.5 ? nextPos + hash3box(1.0 / 128.0) : nextPos, hash1() > 0.25 ? dir : rayDirection, lightDir, alpha, g));
            }
            samplePosition = nextPos;
            rayDirection = nextDir;
        }
    }
    return;
}

void GetDesiredCountSample(VolumeRender& CurrentVolume, vector<SamplePoint>& Samples, int Count, float density_min, float density_max)
{
    Samples.clear();
    int last_print = 0;
    int print_per = Count / 8;
    while (Samples.size() < Count)
    {
        if (Samples.size() / print_per > last_print)
        {
            printf("Getting Samples: %.5f%%\n", float(Samples.size()) / Count * 100.0f);
            last_print = Samples.size() / print_per;
        }
        float3 ori = hash31sphere() * 3.0f;
        float3 dir = normalize(hash31sphere() + normalize(-ori));
        float3 ldir = hash31sphere();
        float Alpha = lerp(density_min, density_max, hash1());//lerp(density_min, density_max, 0.5f);//;/*没有随机*/
        float g = 0.857f;//没有随机
        MeanFreePathSample(CurrentVolume, Samples, ori, dir, ldir, Count, Alpha, g);
    }
}

void DebugSamples(string vpath, string outpath, int count = 512, float alpha = 1.0, float alpha_max = 5.0)
{
    VolumeRender v(vpath);
    vector<SamplePoint> Samples;
    GetDesiredCountSample(v, Samples, count, alpha, alpha_max);
    std::ofstream outfile(outpath);
    for (SamplePoint& s : Samples)
    {
        outfile << setiosflags(ios::fixed) << s.Position.x << ",";
        outfile << setiosflags(ios::fixed) << s.Position.y << ",";
        outfile << setiosflags(ios::fixed) << s.Position.z << ",";
        outfile << setiosflags(ios::fixed) << s.ViewDir.x << ",";
        outfile << setiosflags(ios::fixed) << s.ViewDir.y << ",";
        outfile << setiosflags(ios::fixed) << s.ViewDir.z << ",";
        outfile << setiosflags(ios::fixed) << s.LightDir.x << ",";
        outfile << setiosflags(ios::fixed) << s.LightDir.y << ",";
        outfile << setiosflags(ios::fixed) << s.LightDir.z << ",";
        outfile << std::endl;
    }
}
// Build a local orthonormal basis from a main axis, matching render.cuh behavior.
__device__ float3x3 GetMatrixFromNormal_MRPNN(curandState* seed, float3 v1)
{
    float3 v2, v3;
    v1 = normalize(v1);
    while (true)
    {
        float2 E = float2{ curand_uniform(seed), curand_uniform(seed) };
        float3 r = UniformSampleSphere(E);
        if (fabsf(dot(r, v1)) < 0.01f)
            continue;
        v2 = normalize(cross(v1, r));
        v3 = cross(v2, v1);
        break;
    }
    return float3x3(v1, v2, v3);
}

// Build MRPNN feature triples using the same offsets and HG LUT logic as RadiancePredict.
__device__ void BuildMRPNNFeaturesFromBasis(float3 pos, float3 lightDir, float3 XMain, float3 YMain, float3 ZMain,
    float3 LXMain, float3 LYMain, float3 LZMain, float alpha, float g,
    float* X_Val, float* X_Val_Sub, float* X_Val_Hg)
{
    int randIndex = 0;
    for (int i = 0; i < kMrpnnPC; i++)
    {
        Offset_Layer_ CurrentOffsetInfo = GetSamples23_(i);
        CurrentOffsetInfo.Layer += 0.1f;
        float3 CurrentOffsetPos;
        if (CurrentOffsetInfo.type >= 4)
        {
            CurrentOffsetPos = pos + SphereRandom3(randIndex, CurrentOffsetInfo.Offset, XMain, YMain, ZMain, g);
            randIndex++;
        }
        else
        {
            CurrentOffsetPos = pos + lightDir * CurrentOffsetInfo.Offset;
        }

        X_Val[i] = logf(1.0f + alpha * MipDensityDynamic((int)CurrentOffsetInfo.Layer, CurrentOffsetPos) / 64.0f);

        if (CurrentOffsetInfo.localindex == 0)
        {
            float3 MsDir = XMain;
            X_Val_Hg[i] = logf(HenyeyGreenstein(dot(MsDir, lightDir), g) + 1.0f);
        }
        else
        {
            float3 MsDir = normalize(CurrentOffsetPos - pos);
            float Radius = float(1 << (int)CurrentOffsetInfo.Layer) / 256.0f;
            float Angle = atan(0.5f * Radius / CurrentOffsetInfo.Offset);
            float cos = dot(XMain, MsDir);
            float cos2 = dot(LXMain, MsDir);
            float u = cos * 0.5f + 0.5f;
            float u2 = cos2 * 0.5f + 0.5f;
            float v = Angle / (3.1415926535f * 60.0f / 180.0f);
            float HG0 = tex2D<float>(_HGLut, u, v);
            float HG1 = tex2D<float>(_HGLut, u2, v);
            X_Val_Hg[i] = logf(HG0 * HG1 + 1.0f);
        }

        int tr_mip = (int)CurrentOffsetInfo.Layer - 1;
        if (tr_mip < 0)
            tr_mip = 0;
        X_Val_Sub[i] = ShadowTerm_TRTex(CurrentOffsetPos, LXMain, XMain, float3{ 1.0f,1.0f,1.0f }, g, tr_mip).x;
    }
}

// GPU kernel: build MRPNN inputs aligned with RadiancePredict.
// Summary: For each sample, generate the same feature triple (X_Val/X_Val_Sub/X_Val_Hg)
//          that RadiancePredict consumes, using identical offsets, HG LUT lookup, and TR terms.
// Details: The only differences versus live inference are the provided sample point/directions
//          and the RNG seed used to build the local bases and random offset directions.
__global__ void BuildMRPNNInputKernel(const MRPSample* samples, int count, float3 scatterrate, unsigned int seed, MRPNNInputRecord* out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;

    MRPSample s = samples[idx];
    if (!s.active)
    {
        MRPNNInputRecord* rec = &out[idx];
        for (int i = 0; i < kMrpnnPC; i++)
        {
            rec->X_Val[i] = 0.0f;
            rec->X_Val_Sub[i] = 0.0f;
            rec->X_Val_Hg[i] = 0.0f;
        }
        rec->pos = s.Position;
        rec->viewDir = normalize(s.ViewDir);
        rec->lightDir = normalize(s.LightDir);
        rec->alpha = s.Alpha;
        rec->active = 0;
        rec->g = s.g;
        rec->gamma = 0.0f;
        rec->scatter[0] = scatterrate.x;
        rec->scatter[1] = scatterrate.y;
        rec->scatter[2] = scatterrate.z;
        return;
    }
    curandState rng;
    curand_init(seed, idx, 0, &rng);

    float3 viewDir = normalize(s.ViewDir);
    float3 lightDir = normalize(s.LightDir);
    float3x3 mainBasis = GetMatrixFromNormal_MRPNN(&rng, viewDir);
    float3x3 lightBasis = GetMatrixFromNormal_MRPNN(&rng, lightDir);

    float3 XMain = mainBasis.x;
    float3 YMain = mainBasis.y;
    float3 ZMain = mainBasis.z;
    float3 LXMain = lightBasis.x;
    float3 LYMain = lightBasis.y;
    float3 LZMain = lightBasis.z;

    MRPNNInputRecord* rec = &out[idx];

    float cosGamma = dot(XMain, LXMain);
    cosGamma = fminf(fmaxf(cosGamma, -1.0f), 1.0f);
    rec->gamma = acosf(cosGamma);
    rec->pos = s.Position;
    rec->viewDir = viewDir;
    rec->lightDir = lightDir;
    rec->alpha = s.Alpha;
    rec->active = 1;
    rec->g = s.g;
    rec->scatter[0] = scatterrate.x;
    rec->scatter[1] = scatterrate.y;
    rec->scatter[2] = scatterrate.z;

    int randIndex = 0;
    for (int i = 0; i < kMrpnnPC; i++)
    {
        Offset_Layer_ CurrentOffsetInfo = GetSamples23_(i);
        CurrentOffsetInfo.Layer += 0.1f;

        float3 CurrentOffsetPos;
        if (CurrentOffsetInfo.type >= 4)
        {
            CurrentOffsetPos = s.Position + SphereRandom3(randIndex, CurrentOffsetInfo.Offset, XMain, YMain, ZMain, s.g);
            randIndex++;
        }
        else
        {
            CurrentOffsetPos = s.Position + lightDir * CurrentOffsetInfo.Offset;
        }

        rec->X_Val[i] = logf(1.0f + s.Alpha * MipDensityDynamic((int)CurrentOffsetInfo.Layer, CurrentOffsetPos) / 64.0f);

        if (CurrentOffsetInfo.localindex == 0)
        {
            float3 MsDir = XMain;
            rec->X_Val_Hg[i] = logf(HenyeyGreenstein(dot(MsDir, lightDir), s.g) + 1.0f);
        }
        else
        {
            float3 MsDir = normalize(CurrentOffsetPos - s.Position);
            float Radius = float(1 << (int)CurrentOffsetInfo.Layer) / 256.0f;
            float Angle = atan(0.5f * Radius / CurrentOffsetInfo.Offset);
            float cos = dot(XMain, MsDir);
            float cos2 = dot(LXMain, MsDir);
            float u = cos * 0.5f + 0.5f;
            float u2 = cos2 * 0.5f + 0.5f;
            float v = Angle / (3.1415926535f * 60.0f / 180.0f);
            float HG0 = tex2D<float>(_HGLut, u, v);
            float HG1 = tex2D<float>(_HGLut, u2, v);
            rec->X_Val_Hg[i] = logf(HG0 * HG1 + 1.0f);
        }

        int tr_mip = (int)CurrentOffsetInfo.Layer - 1;
        if (tr_mip < 0)
            tr_mip = 0;
        rec->X_Val_Sub[i] = ShadowTerm_TRTex(CurrentOffsetPos, LXMain, XMain, float3{ 1.0f,1.0f,1.0f }, s.g, tr_mip).x;
    }
}

// Generate samples with fixed alpha/g/lightDir to match MRPNN input assumptions.
void GetDesiredCountSample_MRPNN(VolumeRender& CurrentVolume, vector<SamplePoint>& Samples, int Count, float alpha, float g, float3 lightDir)
{
    Samples.clear();
    int last_print = 0;
    int print_per = Count / 8;
    float3 ldir = normalize(lightDir);
    while (Samples.size() < Count)
    {
        if (Samples.size() / print_per > last_print)
        {
            printf("Getting Samples: %.5f%%\n", float(Samples.size()) / Count * 100.0f);
            last_print = Samples.size() / print_per;
        }
        float3 ori = hash31sphere() * 3.0f;
        float3 dir = normalize(hash31sphere() + normalize(-ori));
        MeanFreePathSample(CurrentVolume, Samples, ori, dir, ldir, Count, alpha, g);
    }
}

static void BuildMRPNNInputsGPU(const vector<MRPSample>& samples, float3 scatterrate, vector<MRPNNInputRecord>& out)
{
    // Count inputs and reset output; nothing to do if there are no samples.
    int count = (int)samples.size();
    out.clear();
    if (count == 0)
        return;

    // Allocate GPU buffers for input samples and output feature records.
    MRPSample* d_samples = nullptr;
    MRPNNInputRecord* d_out = nullptr;
    cudaMalloc(&d_samples, sizeof(MRPSample) * count);
    cudaMalloc(&d_out, sizeof(MRPNNInputRecord) * count);
    // Upload sample data to the GPU.
    cudaMemcpy(d_samples, samples.data(), sizeof(MRPSample) * count, cudaMemcpyHostToDevice);

    // Launch the feature-build kernel (one thread per sample).
    int block = 128;
    int grid = (count + block - 1) / block;
    // Seed for any randomized sampling inside the kernel (per-dispatch).
    unsigned int seed = (unsigned int)std::chrono::system_clock::now().time_since_epoch().count();
    BuildMRPNNInputKernel<<<grid, block>>>(d_samples, count, scatterrate, seed, d_out);
    // Ensure kernel finishes before we read results back.
    cudaDeviceSynchronize();

    // Download computed features back to host.
    out.resize(count);
    cudaMemcpy(out.data(), d_out, sizeof(MRPNNInputRecord) * count, cudaMemcpyDeviceToHost);

    // Release GPU temporary buffers.
    cudaFree(d_samples);
    cudaFree(d_out);
}

// Validation render: match NNPredict sampling/basis and compare MRPNN vs from-features.
__global__ void RenderMRPNNValidationKernel(int2 size, float3 ori, float3 up, float3 right, float3 lightDir, float3 lightColor,
    float alpha, float g, float3 scatterrate, float3* out_mrpnn, float3* out_from_features)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= size.x || j >= size.y)
        return;

    int idx = i * size.x + j;

    curandState seed_jitter;
    InitRandLocal(&seed_jitter);
    float u = 1.0f - (j + RandLocal(&seed_jitter)) / size.x;
    float v = (i + RandLocal(&seed_jitter)) / size.y;

    float3 forward = normalize(-ori);
    float3 dir = forward + (right * (u * 2.0f - 1.0f)) + (up * (v * 2.0f - 1.0f));
    dir = normalize(dir);

    curandState seed;
    InitRandLocal(&seed);
    float4 spoint = GetSamplePointLocal(&seed, ori, dir, alpha);
    if (spoint.w <= 0.0f)
    {
        float3 sky = SkyBox(dir);
        out_mrpnn[idx] = sky;
        out_from_features[idx] = sky;
        return;
    }

    float3 pos = make_float3(spoint);
    float3 lightDirN = normalize(lightDir);

    float3x3 mainBasis = GetMatrixFromNormal_MRPNN(&seed, dir);
    float3x3 lightBasis = GetMatrixFromNormal_MRPNN(&seed, lightDirN);

    float3 XMain = mainBasis.x;
    float3 YMain = mainBasis.y;
    float3 ZMain = mainBasis.z;
    float3 LXMain = lightBasis.x;
    float3 LYMain = lightBasis.y;
    float3 LZMain = lightBasis.z;

    float X_Val[kMrpnnPC];
    float X_Val_Sub[kMrpnnPC];
    float X_Val_Hg[kMrpnnPC];
    BuildMRPNNFeaturesFromBasis(pos, lightDirN, XMain, YMain, ZMain, LXMain, LYMain, LZMain, alpha, g, X_Val, X_Val_Sub, X_Val_Hg);

    float cosGamma = dot(XMain, LXMain);
    cosGamma = fminf(fmaxf(cosGamma, -1.0f), 1.0f);
    float gamma = acosf(cosGamma);

    float3 scatter_input = scatterrate / 1.001f;
    curandState seed_mrpnn = seed;
    float3 pred_mrpnn = RadiancePredict(&seed_mrpnn, true, pos, lightDirN, XMain, YMain, ZMain, LXMain, LYMain, LZMain, alpha, g, scatter_input);
    float3 pred_from_features = RadiancePredict_FromFeatures(X_Val, X_Val_Sub, X_Val_Hg, g, gamma, scatter_input);

    float dis = RayBoxDistance(pos, LXMain);
    float phase = HenyeyGreenstein(dot(XMain, LXMain), g);

    curandState seed_tr_mrpnn = seed_mrpnn;
    curandState seed_tr_feat = seed_mrpnn;
    float tr_mrpnn = TrLocal(&seed_tr_mrpnn, pos, LXMain, dis, alpha);
    float tr_feat = TrLocal(&seed_tr_feat, pos, LXMain, dis, alpha);

    pred_mrpnn = pred_mrpnn + tr_mrpnn * phase;
    pred_from_features = pred_from_features + tr_feat * phase;

    out_mrpnn[idx] = pred_mrpnn * lightColor * scatterrate;
    out_from_features[idx] = pred_from_features * lightColor * scatterrate;
}

static void RenderMRPNNValidationGPU(int2 size, float3 ori, float3 up, float3 right, float3 lightDir, float3 lightColor,
    float alpha, float g, float3 scatterrate, vector<float3>& out_mrpnn, vector<float3>& out_from_features)
{
    int count = size.x * size.y;
    out_mrpnn.clear();
    out_from_features.clear();
    if (count <= 0)
        return;

    float3* d_mrpnn = nullptr;
    float3* d_from_features = nullptr;
    cudaMalloc(&d_mrpnn, sizeof(float3) * count);
    cudaMalloc(&d_from_features, sizeof(float3) * count);

    dim3 block(8, 4);
    dim3 grid((size.x + block.x - 1) / block.x, (size.y + block.y - 1) / block.y);
    RenderMRPNNValidationKernel<<<grid, block>>>(size, ori, up, right, lightDir, lightColor, alpha, g, scatterrate, d_mrpnn, d_from_features);
    cudaDeviceSynchronize();

    out_mrpnn.resize(count);
    out_from_features.resize(count);
    cudaMemcpy(out_mrpnn.data(), d_mrpnn, sizeof(float3) * count, cudaMemcpyDeviceToHost);
    cudaMemcpy(out_from_features.data(), d_from_features, sizeof(float3) * count, cudaMemcpyDeviceToHost);

    cudaFree(d_mrpnn);
    cudaFree(d_from_features);
}

// Local PT radiance estimator (mirrors GetSample in render.cuh but uses local RNG helpers).
__device__ float3 GetSampleLocal(curandState* seed, float3 ori, float3 dir, float3 lightDir,
    float3 lightColor, float alpha, int multiScatter, float g, int sampleNum, float3 scatterrate)
{
    float3 res = { 0.0f, 0.0f, 0.0f };
    for (int i = 0; i < sampleNum; i++)
    {
        float3 samplePosition = ori;
        float3 rayDirection = SampleHenyeyGreenstein(RandLocal(seed), RandLocal(seed), dir, g);
        float3 current_scatter_rate = { 1.0f, 1.0f, 1.0f };

        for (int scatter_num = 0; scatter_num < multiScatter; scatter_num++)
        {
            float3 nextPos, nextDir;
            float dis = RayBoxDistance(samplePosition, rayDirection);
            bool in_volume = DeterminateNextVertexLocal(seed, alpha, g, samplePosition, rayDirection, dis, &nextPos, &nextDir);
            if (!in_volume)
            {
                res = res + SkyBox(rayDirection) * current_scatter_rate;
                break;
            }

            samplePosition = nextPos;
            current_scatter_rate = current_scatter_rate * scatterrate * 1.001f;

            dis = RayBoxDistance(samplePosition, lightDir);
            float light_phase = HenyeyGreenstein(dot(rayDirection, lightDir), g);
            res = res + lightColor * current_scatter_rate * (TrLocal(seed, samplePosition, lightDir, dis, alpha) * light_phase);

            rayDirection = nextDir;
        }
    }
    return res / sampleNum;
}

__global__ void RenderPTSamplesKernel(const MRPSample* samples, int count, float3 lightColor, float3 scatterrate,
    int multiScatter, int sampleNum, float3* output)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;

    MRPSample s = samples[idx];
    if (!s.active)
    {
        output[idx] = SkyBox(normalize(s.ViewDir));
        return;
    }

    curandState seed;
    InitRandLocal(&seed);
    output[idx] = GetSampleLocal(&seed, s.Position, s.ViewDir, s.LightDir, lightColor, s.Alpha, multiScatter, s.g, sampleNum, scatterrate);
}

static void RenderPTSamplesGPU(const vector<MRPSample>& samples, float3 lightColor, float3 scatterrate, int multiScatter, int sampleNum, vector<float3>& out, int rand_seed = -1)
{
    int count = (int)samples.size();
    out.clear();
    if (count == 0)
        return;

    if (rand_seed < 0)
        rand_seed = (int)std::chrono::system_clock::now().time_since_epoch().count();
    cudaMemcpyToSymbol(randNum, &rand_seed, sizeof(int), 0, cudaMemcpyHostToDevice);

    MRPSample* d_samples = nullptr;
    float3* d_out = nullptr;
    cudaMalloc(&d_samples, sizeof(MRPSample) * count);
    cudaMalloc(&d_out, sizeof(float3) * count);
    cudaMemcpy(d_samples, samples.data(), sizeof(MRPSample) * count, cudaMemcpyHostToDevice);

    int block = 128;
    int grid = (count + block - 1) / block;
    RenderPTSamplesKernel<<<grid, block>>>(d_samples, count, lightColor, scatterrate, multiScatter, sampleNum, d_out);
    cudaDeviceSynchronize();

    out.resize(count);
    cudaMemcpy(out.data(), d_out, sizeof(float3) * count, cudaMemcpyDeviceToHost);

    cudaFree(d_samples);
    cudaFree(d_out);
}

__global__ void RenderMRPNNDirectKernel(const MRPSample* samples, int count, float3 lightColor, float3 scatterrate, unsigned int seed, float3* output)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;

    MRPSample s = samples[idx];
    if (!s.active)
    {
        output[idx] = SkyBox(normalize(s.ViewDir));
        return;
    }

    curandState rng;
    curand_init(seed, idx, 0, &rng);

    float3 viewDir = normalize(s.ViewDir);
    float3 lightDir = normalize(s.LightDir);
    float3x3 mainBasis = GetMatrixFromNormal_MRPNN(&rng, viewDir);
    float3x3 lightBasis = GetMatrixFromNormal_MRPNN(&rng, lightDir);

    float3 XMain = mainBasis.x;
    float3 YMain = mainBasis.y;
    float3 ZMain = mainBasis.z;
    float3 LXMain = lightBasis.x;
    float3 LYMain = lightBasis.y;
    float3 LZMain = lightBasis.z;

    float3 scatter_input = scatterrate / 1.001f;
    float3 pred = RadiancePredict(&rng, true, s.Position, lightDir, XMain, YMain, ZMain, LXMain, LYMain, LZMain, s.Alpha, s.g, scatter_input);

    float dis = RayBoxDistance(s.Position, LXMain);
    float phase = HenyeyGreenstein(dot(XMain, LXMain), s.g);
    float tr = TrLocal(&rng, s.Position, LXMain, dis, s.Alpha);
    pred = pred + tr * phase;

    output[idx] = pred * lightColor * scatterrate;
}

static void RenderMRPNNDirectGPU(const vector<MRPSample>& samples, float3 lightColor, float3 scatterrate, vector<float3>& out, unsigned int seed = 0)
{
    int count = (int)samples.size();
    out.clear();
    if (count == 0)
        return;

    MRPSample* d_samples = nullptr;
    float3* d_out = nullptr;
    cudaMalloc(&d_samples, sizeof(MRPSample) * count);
    cudaMalloc(&d_out, sizeof(float3) * count);
    cudaMemcpy(d_samples, samples.data(), sizeof(MRPSample) * count, cudaMemcpyHostToDevice);

    int block = 128;
    int grid = (count + block - 1) / block;
    RenderMRPNNDirectKernel<<<grid, block>>>(d_samples, count, lightColor, scatterrate, seed, d_out);
    cudaDeviceSynchronize();

    out.resize(count);
    cudaMemcpy(out.data(), d_out, sizeof(float3) * count, cudaMemcpyDeviceToHost);

    cudaFree(d_samples);
    cudaFree(d_out);
}

// CPU-side single-scatter sample along a ray (mirrors GetSamplePoint logic).
static bool GetSamplePointCPU(VolumeRender& volume, float3 ori, float3 dir, float alpha, float g, float3* outPos)
{
    dir = normalize(dir);
    float dis = RayBoxOffset_(ori, dir);
    if (dis < 0)
        return false;

    float3 samplePosition = ori + dir * dis;
    float3 rayDirection = dir;
    float max_dis = RayBoxDistance_(samplePosition, rayDirection);
    float3 p0, p1;
    bool in_volume = DeterminateNextVertex(volume, alpha, 0.0f, samplePosition, rayDirection, max_dis, &p0, &p1);
    if (!in_volume)
        return false;

    *outPos = p0;
    return true;
}

// Render a frame from precomputed MRPNN features (bypasses feature generation in RadiancePredict).
__global__ void RenderFromMRPNNInputsKernel(const MRPNNInputRecord* inputs, int count, float3 lightColor, float3* output)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;

    const MRPNNInputRecord* rec = &inputs[idx];
    if (!rec->active)
    {
        output[idx] = SkyBox(rec->viewDir);
        return;
    }

    float3 scatter = float3{ rec->scatter[0], rec->scatter[1], rec->scatter[2] };
    float3 pred = RadiancePredict_FromFeatures(rec->X_Val, rec->X_Val_Sub, rec->X_Val_Hg, rec->g, rec->gamma, scatter / 1.001f);

    float phase = HenyeyGreenstein(dot(rec->viewDir, rec->lightDir), rec->g);
    float3 tr = ShadowTerm_TRTex(rec->pos, rec->lightDir, rec->viewDir, float3{ 1.0f,1.0f,1.0f }, rec->g, 0);
    pred = pred + tr * phase;

    output[idx] = pred * lightColor * scatter;
}

// Host wrapper for MRPNN feature-based rendering.
static void RenderFromMRPNNInputsGPU(const vector<MRPNNInputRecord>& inputs, float3 lightColor, vector<float3>& out)
{
    int count = (int)inputs.size();
    out.clear();
    if (count == 0)
        return;

    MRPNNInputRecord* d_inputs = nullptr;
    float3* d_output = nullptr;
    cudaMalloc(&d_inputs, sizeof(MRPNNInputRecord) * count);
    cudaMalloc(&d_output, sizeof(float3) * count);
    cudaMemcpy(d_inputs, inputs.data(), sizeof(MRPNNInputRecord) * count, cudaMemcpyHostToDevice);

    int block = 128;
    int grid = (count + block - 1) / block;
    RenderFromMRPNNInputsKernel<<<grid, block>>>(d_inputs, count, lightColor, d_output);
    cudaDeviceSynchronize();

    out.resize(count);
    cudaMemcpy(out.data(), d_output, sizeof(float3) * count, cudaMemcpyDeviceToHost);

    cudaFree(d_inputs);
    cudaFree(d_output);
}

// Save an HDR float3 buffer to BMP using ACES+Gamma tone mapping.
static void SaveFloat3Bmp(const std::string& pathNoExt, const vector<float3>& img, int2 size, float exposure = 1.0f)
{
    vector<unsigned char> pixels(size.x * size.y * 4);
    for (int i = 0; i < size.x * size.y; i++)
    {
        float3 color = img[i] * exposure;
        color = Camera::ACES(color);
        color = Camera::Gamma(color);
        color = saturate_(color);
        pixels[i * 4 + 0] = (unsigned char)(color.x * 255.0f);
        pixels[i * 4 + 1] = (unsigned char)(color.y * 255.0f);
        pixels[i * 4 + 2] = (unsigned char)(color.z * 255.0f);
        pixels[i * 4 + 3] = 255;
    }
    SaveBMP(pixels.data(), size.x, size.y, pathNoExt.c_str());
}

static void WriteMRPNNDatasetCsv(std::ofstream& outfile, const vector<MRPNNInputRecord>& inputs, const vector<float3>& radiances)
{
    int count = (int)inputs.size();
    for (int i = 0; i < count; i++)
    {
        const MRPNNInputRecord& in = inputs[i];
        for (int j = 0; j < kMrpnnPC; j++)
            outfile << setiosflags(ios::fixed) << in.X_Val[j] << ",";
        for (int j = 0; j < kMrpnnPC; j++)
            outfile << setiosflags(ios::fixed) << in.X_Val_Sub[j] << ",";
        for (int j = 0; j < kMrpnnPC; j++)
            outfile << setiosflags(ios::fixed) << in.X_Val_Hg[j] << ",";
        outfile << setiosflags(ios::fixed) << in.g << ",";
        outfile << setiosflags(ios::fixed) << in.gamma << ",";
        outfile << setiosflags(ios::fixed) << in.scatter[0] << ",";
        outfile << setiosflags(ios::fixed) << in.scatter[1] << ",";
        outfile << setiosflags(ios::fixed) << in.scatter[2] << ",";
        outfile << setiosflags(ios::fixed) << radiances[i].x << ",";
        outfile << setiosflags(ios::fixed) << radiances[i].y << ",";
        outfile << setiosflags(ios::fixed) << radiances[i].z << std::endl;
    }
}

static void WriteMRPNNDatasetCsvWithRaw(std::ofstream& outfile, const vector<MRPNNInputRecord>& inputs, const vector<float3>& radiances, const std::string& volumeName)
{
    int count = (int)inputs.size();
    for (int i = 0; i < count; i++)
    {
        const MRPNNInputRecord& in = inputs[i];
        for (int j = 0; j < kMrpnnPC; j++)
            outfile << setiosflags(ios::fixed) << in.X_Val[j] << ",";
        for (int j = 0; j < kMrpnnPC; j++)
            outfile << setiosflags(ios::fixed) << in.X_Val_Sub[j] << ",";
        for (int j = 0; j < kMrpnnPC; j++)
            outfile << setiosflags(ios::fixed) << in.X_Val_Hg[j] << ",";
        outfile << setiosflags(ios::fixed) << in.g << ",";
        outfile << setiosflags(ios::fixed) << in.gamma << ",";
        outfile << setiosflags(ios::fixed) << in.scatter[0] << ",";
        outfile << setiosflags(ios::fixed) << in.scatter[1] << ",";
        outfile << setiosflags(ios::fixed) << in.scatter[2] << ",";
        outfile << setiosflags(ios::fixed) << radiances[i].x << ",";
        outfile << setiosflags(ios::fixed) << radiances[i].y << ",";
        outfile << setiosflags(ios::fixed) << radiances[i].z << ",";
        outfile << volumeName << ",";
        outfile << setiosflags(ios::fixed) << in.pos.x << ",";
        outfile << setiosflags(ios::fixed) << in.pos.y << ",";
        outfile << setiosflags(ios::fixed) << in.pos.z << ",";
        outfile << setiosflags(ios::fixed) << in.viewDir.x << ",";
        outfile << setiosflags(ios::fixed) << in.viewDir.y << ",";
        outfile << setiosflags(ios::fixed) << in.viewDir.z << ",";
        outfile << setiosflags(ios::fixed) << in.lightDir.x << ",";
        outfile << setiosflags(ios::fixed) << in.lightDir.y << ",";
        outfile << setiosflags(ios::fixed) << in.lightDir.z << ",";
        outfile << setiosflags(ios::fixed) << in.alpha << std::endl;
    }
}

static std::string TrimString(const std::string& s)
{
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos)
        return "";
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

static bool ParseCsvLine(const std::string& line, std::vector<std::string>& fields)
{
    fields.clear();
    std::string token;
    std::stringstream ss(line);
    while (std::getline(ss, token, ','))
        fields.push_back(TrimString(token));
    return !fields.empty();
}

static bool ParseFloatField(const std::string& s, float& out)
{
    char* end = nullptr;
    out = strtof(s.c_str(), &end);
    return end != s.c_str();
}

static int ValidateMRPNNTrainRow(const std::string& csvPath, int rowIndex, const std::string& volumeRoot)
{
    if (rowIndex < 0)
    {
        printf("Invalid row index: %d\n", rowIndex);
        return 1;
    }

    std::ifstream infile(csvPath);
    if (!infile.is_open())
    {
        printf("Failed to open CSV: %s\n", csvPath.c_str());
        return 1;
    }

    std::string line;
    int current = -1;
    std::vector<std::string> fields;
    bool found = false;

    while (std::getline(infile, line))
    {
        if (line.empty() || line[0] == '#')
            continue;
        current++;
        if (current == rowIndex)
        {
            if (!ParseCsvLine(line, fields))
            {
                printf("Failed to parse row %d\n", rowIndex);
                return 1;
            }
            found = true;
            break;
        }
    }

    if (!found)
    {
        printf("Row %d not found in %s\n", rowIndex, csvPath.c_str());
        return 1;
    }

    const int expected = kMrpnnPC * 3 + 1 + 1 + 3 + 3 + 1 + 3 + 3 + 3 + 1;
    if ((int)fields.size() < expected)
    {
        printf("Row %d has %d fields, expected %d\n", rowIndex, (int)fields.size(), expected);
        return 1;
    }

    MRPNNInputRecord rec = {};
    float3 gt = { 0.0f, 0.0f, 0.0f };
    int idx = 0;
    float tmp = 0.0f;

    for (int i = 0; i < kMrpnnPC; i++)
    {
        if (!ParseFloatField(fields[idx++], tmp)) return 1;
        rec.X_Val[i] = tmp;
    }
    for (int i = 0; i < kMrpnnPC; i++)
    {
        if (!ParseFloatField(fields[idx++], tmp)) return 1;
        rec.X_Val_Sub[i] = tmp;
    }
    for (int i = 0; i < kMrpnnPC; i++)
    {
        if (!ParseFloatField(fields[idx++], tmp)) return 1;
        rec.X_Val_Hg[i] = tmp;
    }

    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.g = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.gamma = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.scatter[0] = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.scatter[1] = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.scatter[2] = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    gt.x = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    gt.y = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    gt.z = tmp;

    std::string volumeName = fields[idx++];
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.pos.x = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.pos.y = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.pos.z = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.viewDir.x = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.viewDir.y = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.viewDir.z = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.lightDir.x = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.lightDir.y = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.lightDir.z = tmp;
    if (!ParseFloatField(fields[idx++], tmp)) return 1;
    rec.alpha = tmp;
    rec.active = 1;

    std::string root = volumeRoot;
    if (!root.empty())
    {
        char last = root.back();
        if (last != '/' && last != '\\')
            root += "/";
    }
    VolumeRender v(root + volumeName);
    v.UpdateHGLut(rec.g);
    v.Update_TR(rec.lightDir, rec.alpha);

    vector<MRPNNInputRecord> inputs(1, rec);
    vector<float3> pred;
    RenderFromMRPNNInputsGPU(inputs, float3{ 1.0f, 1.0f, 1.0f }, pred);

    MRPSample sample = {};
    sample.Position = rec.pos;
    sample.ViewDir = rec.viewDir;
    sample.LightDir = rec.lightDir;
    sample.Alpha = rec.alpha;
    sample.g = rec.g;
    sample.active = 1;

    vector<MRPSample> samples(1, sample);
    vector<float3> pt;
    RenderPTSamplesGPU(samples, float3{ 1.0f, 1.0f, 1.0f }, float3{ rec.scatter[0], rec.scatter[1], rec.scatter[2] }, 512, 1024, pt, 0);

    vector<float3> direct;
    RenderMRPNNDirectGPU(samples, float3{ 1.0f, 1.0f, 1.0f }, float3{ rec.scatter[0], rec.scatter[1], rec.scatter[2] }, direct, 0);

    float3 pred_val = pred.empty() ? float3{ 0.0f, 0.0f, 0.0f } : pred[0];
    float3 pt_val = pt.empty() ? float3{ 0.0f, 0.0f, 0.0f } : pt[0];
    float3 direct_val = direct.empty() ? float3{ 0.0f, 0.0f, 0.0f } : direct[0];

    auto abs3 = [](float3 v) {
        return float3{ fabsf(v.x), fabsf(v.y), fabsf(v.z) };
        };
    float3 diff_pred = abs3(pred_val - gt);
    float3 diff_direct = abs3(direct_val - gt);
    float3 diff_pt = abs3(pt_val - gt);

    printf("Row %d volume=%s\n", rowIndex, volumeName.c_str());
    printf("GT(stored)            = %.6f %.6f %.6f\n", gt.x, gt.y, gt.z);
    printf("PT(recomputed)        = %.6f %.6f %.6f\n", pt_val.x, pt_val.y, pt_val.z);
    printf("PT diff               = %.6f %.6f %.6f\n", diff_pt.x, diff_pt.y, diff_pt.z);
    printf("MRPNN(from_features)  = %.6f %.6f %.6f\n", pred_val.x, pred_val.y, pred_val.z);
    printf("MRPNN diff            = %.6f %.6f %.6f\n", diff_pred.x, diff_pred.y, diff_pred.z);
    printf("MRPNN(direct)         = %.6f %.6f %.6f\n", direct_val.x, direct_val.y, direct_val.z);
    printf("MRPNN(direct) diff    = %.6f %.6f %.6f\n", diff_direct.x, diff_direct.y, diff_direct.z);

    return 0;
}

static int GenerateMRPNNInputDataset()
{
    std::string DataPath = "./TrainData/";
    std::string DataName = "MRPNN_Input_10000.csv";
    std::string RelativePath = "./TestCase/";
    vector<std::string> DataList;
    DataList.push_back("CLOUD0.bin");
    DataList.push_back("CLOUD1.bin");
    DataList.push_back("MODEL0.bin");
    DataList.push_back("MODEL1.bin");
    vector<float> DensityMin;
    DensityMin.push_back(0.5f);
    DensityMin.push_back(0.5f);
    DensityMin.push_back(1.0f);
    DensityMin.push_back(0.5f);
    vector<float> DensityMax;
    DensityMax.push_back(6.0f);
    DensityMax.push_back(12.0f);
    DensityMax.push_back(40.0f);
    DensityMax.push_back(6.0f);

    const int CountAll = 10000;
    const int MiniLoopCount = 1;
    int CountPer = CountAll / DataList.size() / MiniLoopCount;

    float3 lightDir = normalize(float3{ 1.0f, 1.0f, 1.0f });
    float g = 0.857f;
    float3 scatterrate = { 1.0f, 1.0f, 1.0f };
    float3 lightColor = { 1.0f, 1.0f, 1.0f };

    std::ofstream outfile(DataPath + DataName);
    outfile << "# " << CountAll << " x MRPNNInput (X_Val[192], X_Val_Sub[192], X_Val_Hg[192], g, gamma, scatterRGB, RadianceRGB)" << std::endl;

    for (int l = 0; l < MiniLoopCount; l++)
    {
        for (int i = 0; i < DataList.size(); i++)
        {
            std::string CurrentData = DataList[i];
            float CurrentDensityMin = DensityMin[i];
            float CurrentDensityMax = DensityMax[i];
            float alpha = 0.5f * (CurrentDensityMin + CurrentDensityMax);

            VolumeRender v(RelativePath + CurrentData);
            v.UpdateHGLut(g);
            v.Update_TR(lightDir, alpha);

            vector<SamplePoint> Samples;
            GetDesiredCountSample_MRPNN(v, Samples, CountPer, alpha, g, lightDir);

            vector<float3> SampleOris;
            vector<float3> SampleDirs;
            vector<float3> SampleLDirs;
            vector<float> SampleAlphas;
            vector<float> SampleGs;
            vector<float> SampleScatters;
            vector<MRPSample> MRPSamples;

            for (int s = 0; s < Samples.size(); s++)
            {
                SamplePoint CurrentSample = Samples[s];
                SampleOris.push_back(CurrentSample.Position);
                SampleDirs.push_back(CurrentSample.ViewDir);
                SampleLDirs.push_back(CurrentSample.LightDir);
                SampleAlphas.push_back(CurrentSample.Alpha);
                SampleGs.push_back(CurrentSample.g);
                SampleScatters.push_back(1.0f);

                MRPSample ms;
                ms.Position = CurrentSample.Position;
                ms.ViewDir = CurrentSample.ViewDir;
                ms.LightDir = CurrentSample.LightDir;
                ms.Alpha = CurrentSample.Alpha;
                ms.g = CurrentSample.g;
                ms.active = 1;
                MRPSamples.push_back(ms);
            }

            vector<float3> CurrentRadiances = v.GetSamples(SampleAlphas, SampleOris, SampleDirs, SampleLDirs, SampleGs, SampleScatters, lightColor, 512, 1024);

            vector<MRPNNInputRecord> Inputs;
            BuildMRPNNInputsGPU(MRPSamples, scatterrate, Inputs);

            WriteMRPNNDatasetCsv(outfile, Inputs, CurrentRadiances);
        }
    }

    outfile.close();
    return 0;
}

static int GenerateMRPNNInputDataset_PT(int countAll, const std::string& dataPath)
{
    std::string DataName = "MRPNN_Input_PT_" + std::to_string(countAll) + ".csv";
    std::string RelativePath = "./TestCase/";
    vector<std::string> DataList;
    DataList.push_back("CLOUD0");
    //DataList.push_back("CLOUD1");
    //DataList.push_back("MODEL0");
    //DataList.push_back("MODEL1");
    vector<float> DensityMin;
    DensityMin.push_back(0.5f);
    DensityMin.push_back(0.5f);
    DensityMin.push_back(1.0f);
    DensityMin.push_back(0.5f);
    vector<float> DensityMax;
    DensityMax.push_back(6.0f);
    DensityMax.push_back(12.0f);
    DensityMax.push_back(40.0f);
    DensityMax.push_back(6.0f);

    const int MiniLoopCount = 1;
    int CountPer = countAll / DataList.size() / MiniLoopCount;

    float3 lightDir = normalize(float3{ 1.0f, 1.0f, 1.0f });
    float g = 0.857f;
    float3 scatterrate = { 1.0f, 1.0f, 1.0f };
    float3 lightColor = { 1.0f, 1.0f, 1.0f };

    std::string outDir = dataPath;
    if (!outDir.empty())
    {
        char last = outDir.back();
        if (last != '/' && last != '\\')
            outDir += "/";
    }
    std::ofstream outfile(outDir + DataName);
    outfile << "# " << countAll << " x MRPNNInput (X_Val[192], X_Val_Sub[192], X_Val_Hg[192], g, gamma, scatterRGB, PT_RadianceRGB, VolumeName, PosXYZ, ViewDirXYZ, LightDirXYZ, Alpha)" << std::endl;

    for (int l = 0; l < MiniLoopCount; l++)
    {
        for (int i = 0; i < DataList.size(); i++)
        {
            std::string CurrentData = DataList[i];
            float CurrentDensityMin = DensityMin[i];
            float CurrentDensityMax = DensityMax[i];
            float alpha = 0.5f * (CurrentDensityMin + CurrentDensityMax);

            VolumeRender v(RelativePath + CurrentData);
            v.UpdateHGLut(g);
            v.Update_TR(lightDir, alpha);

            vector<SamplePoint> Samples;
            GetDesiredCountSample_MRPNN(v, Samples, CountPer, alpha, g, lightDir);

            vector<MRPSample> MRPSamples;

            for (int s = 0; s < Samples.size(); s++)
            {
                SamplePoint CurrentSample = Samples[s];
                MRPSample ms;
                ms.Position = CurrentSample.Position;
                ms.ViewDir = CurrentSample.ViewDir;
                ms.LightDir = CurrentSample.LightDir;
                ms.Alpha = CurrentSample.Alpha;
                ms.g = CurrentSample.g;
                ms.active = 1;
                MRPSamples.push_back(ms);
            }

            vector<float3> CurrentRadiances;
            RenderPTSamplesGPU(MRPSamples, lightColor, scatterrate, 512, 1024, CurrentRadiances);

            vector<MRPNNInputRecord> Inputs;
            BuildMRPNNInputsGPU(MRPSamples, scatterrate, Inputs);

            WriteMRPNNDatasetCsvWithRaw(outfile, Inputs, CurrentRadiances, CurrentData);
        }
    }

    outfile.close();
    return 0;
}

// Validation mode: generate MRPNN inputs for a single volume + view and render from those inputs.
static int GenerateMRPNNValidationView()
{
    std::string RelativePath = "./TestCase/";
    std::string CurrentData = "CLOUD0";
    std::string OutPrefix = "./MRPNN_validate";

    int2 size = { 512, 512 };
    float3 ori = { 0.75f, 0.75f, 0.75f };
    float3 forward = normalize(-ori);
    float3 world_up = { 0.0f, 1.0f, 0.0f };
    float3 right = normalize(cross(forward, world_up));
    float3 up = cross(right, forward);

    float3 lightDir = normalize(float3{ 1.0f, 1.0f, 1.0f });
    float3 lightColor = { 1.0f, 1.0f, 1.0f };
    float g = 0.857f;
    float alpha = 1.0f;
    float3 scatterrate = { 1.001f, 1.001f, 1.001f };

    VolumeRender v(RelativePath + CurrentData);
    v.SetScatterRate(1.001f);
    v.UpdateHGLut(g);
    v.Update_TR(lightDir, alpha);

    int rand_seed = 0;
    cudaMemcpyToSymbol(randNum, &rand_seed, sizeof(int), 0, cudaMemcpyHostToDevice);

    vector<float3> mrpnn;
    vector<float3> from_features;
    RenderMRPNNValidationGPU(size, ori, up, right, lightDir, lightColor, alpha, g, scatterrate, mrpnn, from_features);
    SaveFloat3Bmp(OutPrefix + "_mrpnn", mrpnn, size, 1.0f);
    SaveFloat3Bmp(OutPrefix + "_from_features", from_features, size, 1.0f);

    vector<float3> pt = v.Render(size, ori, up, right, lightDir, VolumeRender::RenderType::PT, g, alpha, lightColor, 64, 1);
    SaveFloat3Bmp(OutPrefix + "_pt", pt, size, 1.0f);


    return 0;
}

int main(int argc, char** argv)
{
    for (int i = 1; i < argc; i++)
    {
        std::string arg = argv[i];
        /*
        if (arg == "--mrpnn")
        {
            return GenerateMRPNNInputDataset();
        }
        */
        if (arg == "--mrpnn-train-pt")
        {
            if (i + 2 >= argc)
            {
                printf("Usage: %s --mrpnn-train-pt <CountAll> <DataPath>\n", argv[0]);
                return 1;
            }
            int countAll = atoi(argv[i + 1]);
            std::string dataPath = argv[i + 2];
            if (countAll <= 0)
            {
                printf("Invalid CountAll: %d\n", countAll);
                return 1;
            }
            return GenerateMRPNNInputDataset_PT(countAll, dataPath);
        }
        if (arg == "--mrpnn-validate-row")
        {
            if (i + 2 >= argc)
            {
                printf("Usage: %s --mrpnn-validate-row <CsvPath> <RowIndex> [VolumeRoot]\n", argv[0]);
                return 1;
            }
            std::string csvPath = argv[i + 1];
            int rowIndex = atoi(argv[i + 2]);
            std::string volumeRoot = "./TestCase/";
            if (i + 3 < argc)
            {
                std::string maybeRoot = argv[i + 3];
                if (!maybeRoot.empty() && maybeRoot[0] != '-')
                    volumeRoot = maybeRoot;
            }
            return ValidateMRPNNTrainRow(csvPath, rowIndex, volumeRoot);
        }
        if (arg == "--mrpnn-validate")
        {
            return GenerateMRPNNValidationView();
        }
    }
    std::string DataPath = "D:/Pytorch/VolumetricNN-main/Release/Data/";
    std::string DataName = "DS_10000.csv";
    std::string RelativePath = "D:/Pytorch/volume-cudagui0408/Build/Release/Data/";
    vector<std::string> DataList;
    DataList.push_back("dense.512.txt");
    DataList.push_back("mediocris_high.512.txt");
    DataList.push_back("cumulus_humilis.512.txt");
    DataList.push_back("cumulus_congestus1.512.txt");
    vector<float> DensityMin;
    DensityMin.push_back(0.5f);
    DensityMin.push_back(0.5f);
    DensityMin.push_back(1.0f);
    DensityMin.push_back(0.5f);
    vector<float> DensityMax;
    DensityMax.push_back(6.0f);
    DensityMax.push_back(12.0f);
    DensityMax.push_back(40.0f);
    DensityMax.push_back(6.0f);

    const int CountAll = 10000;
    const int MiniLoopCount = 1;
    int Computed = 0;
    int CountPer = CountAll / DataList.size() / MiniLoopCount;

    vector<DisneyDescriptor> Data;
    std::ofstream outfile(DataPath + DataName);
    outfile << "# " << CountAll << "x" << "(5,5,9)" << "x" << "10 Layers" << std::endl;
    for (int l = 0; l < MiniLoopCount; l++)
    {
        for (int i = 0; i < DataList.size(); i++)
        {
            Data.clear();
            printf("Processing %.2f%%\n", 100.0 * float(Computed) / Computed);
            printf("Computing:%s\n", DataList[i].c_str());
            printf("Desired Size:%d\n", CountPer);
            std::string CurrentData = DataList[i];
            float CurrentDensityMin = DensityMin[i];
            float CurrentDensityMax = DensityMax[i];
            VolumeRender v(RelativePath + CurrentData);
            printf("Getting Mean Free Path Samples\n");
            vector<SamplePoint> Samples;
            GetDesiredCountSample(v, Samples, CountPer, CurrentDensityMin, CurrentDensityMax);
            vector<float3> SampleOris;
            vector<float3> SampleDirs;
            vector<float3> SampleLDirs;
            vector<float> SampleAlphas;
            vector<float> SampleGs;
            vector<float> SampleScatters;

            printf("RealDataSet Size:%d\n", Samples.size());
            for (int i = 0; i < Samples.size(); i++)
            {
                SamplePoint CurrentSample = Samples[i];
                SampleOris.push_back(CurrentSample.Position);
                SampleDirs.push_back(CurrentSample.ViewDir);
                SampleLDirs.push_back(CurrentSample.LightDir);
                SampleAlphas.push_back(CurrentSample.Alpha);
                SampleGs.push_back(CurrentSample.g);
                SampleScatters.push_back(1.0f);
            }
            float3 LightColor = { 1.0,1.0,1.0 };
            vector<float3> CurrentRadiances = v.GetSamples(SampleAlphas, SampleOris, SampleDirs, SampleLDirs, SampleGs, SampleScatters, LightColor, 512, 1024);
            printf("RealRadianceSet Size:%d\n", CurrentRadiances.size());
            float gap = 0.25f / 1024.0f;
            for (int i = 0; i < CurrentRadiances.size(); i++)
            {
                DisneyDescriptor desc = GetDisneyDesc(v, SampleOris[i] + float3{ 0.5f, 0.5f, 0.5f }, SampleDirs[i], SampleLDirs[i], SampleAlphas[i], gap);
                desc.Radiance = CurrentRadiances[i].x;
                Data.push_back(desc);
            }
            printf("FinalDescSet Size:%d\n", Data.size());

            unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
            std::default_random_engine e(seed);
            std::shuffle(Data.begin(), Data.end(), e);

            const int samplecount = 5 * 5 * 9;
            for (int i = 0; i < Data.size(); i++)
            {
                if (i % (Data.size() / 8) == 0)
                {
                    printf("Output Shuffle_Dataset:%.2f%%\n", 100.0f * (float)i / Data.size());
                }
                DisneyDescriptor& CS = Data[i];
                for (int j = 0; j < 10; j++)
                {
                    for (int k = 0; k < samplecount; k++)
                    {
                        outfile << setiosflags(ios::fixed) << CS.layers[j].density[k] << ",";
                    }
                }
                outfile << setiosflags(ios::fixed) << CS.Gamma << ",";
                outfile << setiosflags(ios::fixed) << CS.Radiance << std::endl;
                Computed++;
            }
        }
    }
    outfile.close();

    return 0;
}
