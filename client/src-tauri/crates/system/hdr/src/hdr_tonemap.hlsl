// D3D11 Compute Shader (cs_5_0): scRGB FP16 -> sRGB 8-bit Max-RGB 保色相色调映射。
// 直接在 GPU 侧完成客户区裁剪，并将 BGR 顺序写入 R8G8B8A8_UNORM UAV（所有 D3D11.0+ 硬件强制支持），
// 使 CPU Staging 纹理内存布局直接为 [B, G, R, 255]，回传带宽减半且免去 CPU 通道交换。

Texture2D<float4> hdrFrame : register(t0);
RWTexture2D<unorm float4> sdrFrame : register(u0);

// 32 字节（16 字节对齐）常量缓冲
cbuffer Parameters : register(b0) {
    float exposureScale; // (80.0 / white_nits) * (brightness_pct / 100.0)
    uint cropLeft;
    uint cropTop;
    uint imageWidth;
    uint imageHeight;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

float sanitizeChannel(float v) {
    // 使用 IEEE-754 位模式直接判定 NaN / +/-Inf / 负值：
    // 相比 isnan()/isinf()，既避免 fxc /WX 触发 X3577 警告，也防止激进优化器折叠 NaN 清洗。
    uint bits = asuint(v);
    uint expBits = bits & 0x7F800000u;
    uint fracBits = bits & 0x007FFFFFu;
    bool isNeg = (bits & 0x80000000u) != 0u;
    if (expBits == 0x7F800000u) {
        if (fracBits != 0u || isNeg) {
            return 0.0;
        }
        return 65504.0;
    }
    if (isNeg) {
        return 0.0;
    }
    return min(v, 65504.0);
}

float encodeSrgb(float value) {
    float x = saturate(value);
    return x <= 0.0031308 ? 12.92 * x : saturate(1.055 * pow(max(x, 0.0), 1.0 / 2.4) - 0.055);
}

[numthreads(16, 16, 1)]
void main(uint3 pixel : SV_DispatchThreadID) {
    if (pixel.x >= imageWidth || pixel.y >= imageHeight) {
        return;
    }

    int3 srcCoord = int3((int)(pixel.x + cropLeft), (int)(pixel.y + cropTop), 0);
    float3 raw = hdrFrame.Load(srcCoord).rgb;
    float3 rgb = float3(
        sanitizeChannel(raw.r),
        sanitizeChannel(raw.g),
        sanitizeChannel(raw.b)
    ) * max(exposureScale, 0.0);

    // Max-RGB 肩部压缩：<= 0.6 保持线性，> 0.6 平滑滚降且三通道同比例缩放，严格保色相。
    float peak = max(rgb.r, max(rgb.g, rgb.b));
    float mapped = peak <= 0.6 ? peak : 0.6 + 0.4 * (1.0 - exp(-(peak - 0.6) / 0.4));
    float ratio = peak > 0.0 ? (mapped / peak) : 0.0;
    rgb = saturate(rgb * ratio);

    // 写入 (b, g, r, 1.0) 使 R8G8B8A8_UNORM 内存字节序直接匹配 OpenCV/ObsycFramework BGR。
    sdrFrame[pixel.xy] = float4(
        encodeSrgb(rgb.b),
        encodeSrgb(rgb.g),
        encodeSrgb(rgb.r),
        1.0
    );
}
