#include "volume.hpp"
#include "camera.hpp"
#include "sample_method.hpp"
#include "GUI.hpp"
#include <chrono>
#include <random>
#include <iomanip>
#include <curand_kernel.h>

#include "renderResources.cuh"
#include "radiancePredict.cuh"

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
            float Angle = atanf(0.5f * Radius / CurrentOffsetInfo.Offset);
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
        output[idx] = float3{ 0.0f, 0.0f, 0.0f };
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

// Validation mode: generate MRPNN inputs for a single volume + view and render from those inputs.
static int GenerateMRPNNValidationView()
{
    std::string RelativePath = "./TestCase/";
    std::string CurrentData = "CLOUD0";
    std::string OutPrefix = "./MRPNN_validate";

    int2 size = { 256, 256 };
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

    vector<MRPSample> samples;
    samples.resize(size.x * size.y);
    for (int i = 0; i < size.x; i++)
    {
        for (int j = 0; j < size.y; j++)
        {
            float u = 1.0f - (j + 0.5f) / size.x;
            float v_uv = (i + 0.5f) / size.y;
            float3 dir = forward + (right * (u * 2.0f - 1.0f)) + (up * (v_uv * 2.0f - 1.0f));
            dir = normalize(dir);

            float3 pos = { 0.0f, 0.0f, 0.0f };
            bool active = GetSamplePointCPU(v, ori, dir, alpha, g, &pos);

            MRPSample ms;
            ms.Position = pos;
            ms.ViewDir = dir;
            ms.LightDir = lightDir;
            ms.Alpha = alpha;
            ms.g = g;
            ms.active = active ? 1 : 0;
            samples[i * size.x + j] = ms;
        }
    }

    vector<MRPNNInputRecord> inputs;
    BuildMRPNNInputsGPU(samples, scatterrate, inputs);

    vector<float3> pred;
    RenderFromMRPNNInputsGPU(inputs, lightColor, pred);
    SaveFloat3Bmp(OutPrefix + "_from_features", pred, size, 1.0f);

    vector<float3> baseline = v.Render(size, ori, up, right, lightDir, VolumeRender::RenderType::MRPNN, g, alpha, lightColor, 1, 1);
    SaveFloat3Bmp(OutPrefix + "_mrpnn", baseline, size, 1.0f);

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