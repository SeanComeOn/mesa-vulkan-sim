#ifndef FP16_BBOX_QUANTIZATION_H
#define FP16_BBOX_QUANTIZATION_H

#include <stdint.h>
#include <math.h>
#include <assert.h>
#include <stdio.h>

// FP16精度模拟：将FP32值量化到FP16精度，然后转换回FP32
// 这模拟了存储为FP16但运算仍用FP32的情况

// 简单的FP16<->FP32转换实现
static inline uint16_t fp32_to_fp16_simple(float f) {
    union { float f; uint32_t i; } u;
    u.f = f;
    
    uint32_t sign = (u.i >> 31) & 0x1;
    uint32_t exp = (u.i >> 23) & 0xFF;
    uint32_t mantissa = u.i & 0x7FFFFF;
    
    // Handle special cases
    if (exp == 0xFF) {
        // Infinity or NaN
        return (sign << 15) | 0x7C00 | (mantissa ? 0x200 : 0);
    }
    
    if (exp == 0) {
        // Zero or denormal - 对于非零值，我们简化处理为最小的normal值
        if (mantissa == 0) {
            return (sign << 15);  // 真正的零
        } else {
            // Denormal值简化为最小的normal值
            return (sign << 15) | (1 << 10);  // exp=1, mantissa=0 (最小normal值)
        }
    }
    
    // Normal case
    int new_exp = exp - 127 + 15;  // Adjust bias from FP32 to FP16
    
    if (new_exp >= 31) {
        // Overflow to infinity
        return (sign << 15) | 0x7C00;
    }
    
    if (new_exp <= 0) {
        // Underflow to zero (simplified, not handling denormals)
        return (sign << 15);
    }
    
    uint32_t new_mantissa = mantissa >> 13;  // Truncate from 23 bits to 10 bits
    
    return (sign << 15) | (new_exp << 10) | new_mantissa;
}

static inline float fp16_to_fp32_simple(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x3FF;
    
    if (exp == 0x1F) {
        // Infinity or NaN
        uint32_t result = (sign << 31) | 0x7F800000 | (mantissa << 13);
        union { uint32_t i; float f; } u;
        u.i = result;
        return u.f;
    }
    
    if (exp == 0) {
        // Zero or denormal
        if (mantissa == 0) {
            union { uint32_t i; float f; } u;
            u.i = sign << 31;
            return u.f;
        }
        // Denormal处理：转换为最小的normal值
        uint32_t new_exp = 1 - 15 + 127;  // 最小的normal exponent
        uint32_t result = (sign << 31) | (new_exp << 23);
        union { uint32_t i; float f; } u;
        u.i = result;
        return u.f;
    }
    
    // Normal case
    uint32_t new_exp = exp - 15 + 127;  // Adjust bias from FP16 to FP32
    uint32_t new_mantissa = mantissa << 13;
    
    uint32_t result = (sign << 31) | (new_exp << 23) | new_mantissa;
    union { uint32_t i; float f; } u;
    u.i = result;
    return u.f;
}

// 量化FP32到FP16精度，然后转换回FP32（简单截断）
static inline float quantize_to_fp16_precision(float value) {
    uint16_t fp16_val = fp32_to_fp16_simple(value);
    return fp16_to_fp32_simple(fp16_val);
}

// 向下量化到FP16精度（用于min边界）：找到 <= 原值的最大FP16值
static inline float quantize_to_fp16_floor(float value) {
    uint16_t fp16_val = fp32_to_fp16_simple(value);
    float quantized = fp16_to_fp32_simple(fp16_val);
    
    // 如果量化后的值大于原值，需要向下调整到下一个更小的FP16值
    if (quantized > value) {
        // 处理特殊情况：避免下溢
        if (fp16_val == 0x8000) {  // 负零
            fp16_val = 0x8001;     // 最小的负denormal（但我们简化为最小负值）
        } else if ((fp16_val & 0x8000) == 0) {  // 正数
            if (fp16_val > 0) {
                fp16_val--;
            }
        } else {  // 负数
            if (fp16_val < 0xFFFF) {
                fp16_val++;
            }
        }
        quantized = fp16_to_fp32_simple(fp16_val);
    }
    
    return quantized;
}

// 向上量化到FP16精度（用于max边界）：找到 >= 原值的最小FP16值
static inline float quantize_to_fp16_ceil(float value) {
    uint16_t fp16_val = fp32_to_fp16_simple(value);
    float quantized = fp16_to_fp32_simple(fp16_val);
    
    // 如果量化后的值小于原值，需要向上调整到下一个更大的FP16值
    if (quantized < value) {
        // 处理特殊情况：避免上溢
        if (fp16_val == 0x0000) {  // 正零
            fp16_val = 0x0001;     // 最小的正denormal（但我们简化为最小正值）
        } else if ((fp16_val & 0x8000) == 0) {  // 正数
            if (fp16_val < 0x7BFF) {  // 避免溢出到无穷大
                fp16_val++;
            }
        } else {  // 负数
            if (fp16_val > 0x8000) {
                fp16_val--;
            }
        }
        quantized = fp16_to_fp32_simple(fp16_val);
    }
    
    return quantized;
}

// 调整bounding box使其在FP16精度下包含原始box
static inline void quantize_bbox_to_fp16_precision(
    float orig_lower_x, float orig_upper_x,
    float orig_lower_y, float orig_upper_y, 
    float orig_lower_z, float orig_upper_z,
    float* new_lower_x, float* new_upper_x,
    float* new_lower_y, float* new_upper_y,
    float* new_lower_z, float* new_upper_z) {
    
    // 对min边界使用向下量化，对max边界使用向上量化
    // 这确保量化后的box始终包含原始box
    
    *new_lower_x = quantize_to_fp16_floor(orig_lower_x);
    *new_upper_x = quantize_to_fp16_ceil(orig_upper_x);
    
    *new_lower_y = quantize_to_fp16_floor(orig_lower_y);
    *new_upper_y = quantize_to_fp16_ceil(orig_upper_y);
    
    *new_lower_z = quantize_to_fp16_floor(orig_lower_z);
    *new_upper_z = quantize_to_fp16_ceil(orig_upper_z);
    
    // 处理FP16下溢导致的问题：如果值太小而下溢
    // 对于正值下溢的情况，使用最小的FP16正值
    if (orig_upper_x > 0.0f && *new_upper_x <= 0.0f) {
        *new_upper_x = fp16_to_fp32_simple(0x0400);  // 最小的normal正值
    }
    if (orig_upper_y > 0.0f && *new_upper_y <= 0.0f) {
        *new_upper_y = fp16_to_fp32_simple(0x0400);
    }
    if (orig_upper_z > 0.0f && *new_upper_z <= 0.0f) {
        *new_upper_z = fp16_to_fp32_simple(0x0400);
    }
    
    // 对于负值下溢的情况
    if (orig_lower_x < 0.0f && *new_lower_x >= 0.0f) {
        *new_lower_x = fp16_to_fp32_simple(0x8400);  // 最小的normal负值
    }
    if (orig_lower_y < 0.0f && *new_lower_y >= 0.0f) {
        *new_lower_y = fp16_to_fp32_simple(0x8400);
    }
    if (orig_lower_z < 0.0f && *new_lower_z >= 0.0f) {
        *new_lower_z = fp16_to_fp32_simple(0x8400);
    }
    
    // 健全性检查：确保边界有效
    assert(*new_lower_x <= *new_upper_x);
    assert(*new_lower_y <= *new_upper_y);
    assert(*new_lower_z <= *new_upper_z);
    
    // 验证包含性：量化后的box必须包含原始box
    // 注意：对于极小值，可能由于FP16精度限制无法完全满足
    if (*new_lower_x > orig_lower_x + 1e-6f) {
        printf("WARNING: lower_x quantization failed: %.9f > %.9f\n", *new_lower_x, orig_lower_x);
    }
    if (*new_upper_x < orig_upper_x - 1e-6f) {
        printf("WARNING: upper_x quantization failed: %.9f < %.9f\n", *new_upper_x, orig_upper_x);
    }
    if (*new_lower_y > orig_lower_y + 1e-6f) {
        printf("WARNING: lower_y quantization failed: %.9f > %.9f\n", *new_lower_y, orig_lower_y);
    }
    if (*new_upper_y < orig_upper_y - 1e-6f) {
        printf("WARNING: upper_y quantization failed: %.9f < %.9f\n", *new_upper_y, orig_upper_y);
    }
    if (*new_lower_z > orig_lower_z + 1e-6f) {
        printf("WARNING: lower_z quantization failed: %.9f > %.9f\n", *new_lower_z, orig_lower_z);
    }
    if (*new_upper_z < orig_upper_z - 1e-6f) {
        printf("WARNING: upper_z quantization failed: %.9f < %.9f\n", *new_upper_z, orig_upper_z);
    }
}

// 统计信息结构
struct fp16_bbox_stats {
    unsigned long total_boxes_processed;
    unsigned long boxes_expanded_x;
    unsigned long boxes_expanded_y; 
    unsigned long boxes_expanded_z;
    float max_expansion_x;
    float max_expansion_y;
    float max_expansion_z;
    float total_volume_expansion;
};

extern struct fp16_bbox_stats g_fp16_bbox_stats;

// 统计函数
static inline void update_fp16_bbox_stats(
    float orig_lower_x, float orig_upper_x,
    float orig_lower_y, float orig_upper_y,
    float orig_lower_z, float orig_upper_z,
    float new_lower_x, float new_upper_x,
    float new_lower_y, float new_upper_y,
    float new_lower_z, float new_upper_z) {
    
    g_fp16_bbox_stats.total_boxes_processed++;
    
    float expand_x = (new_upper_x - new_lower_x) - (orig_upper_x - orig_lower_x);
    float expand_y = (new_upper_y - new_lower_y) - (orig_upper_y - orig_lower_y);
    float expand_z = (new_upper_z - new_lower_z) - (orig_upper_z - orig_lower_z);
    
    if (expand_x > 0) {
        g_fp16_bbox_stats.boxes_expanded_x++;
        if (expand_x > g_fp16_bbox_stats.max_expansion_x) {
            g_fp16_bbox_stats.max_expansion_x = expand_x;
        }
    }
    
    if (expand_y > 0) {
        g_fp16_bbox_stats.boxes_expanded_y++;
        if (expand_y > g_fp16_bbox_stats.max_expansion_y) {
            g_fp16_bbox_stats.max_expansion_y = expand_y;
        }
    }
    
    if (expand_z > 0) {
        g_fp16_bbox_stats.boxes_expanded_z++;
        if (expand_z > g_fp16_bbox_stats.max_expansion_z) {
            g_fp16_bbox_stats.max_expansion_z = expand_z;
        }
    }
    
    float orig_volume = (orig_upper_x - orig_lower_x) * (orig_upper_y - orig_lower_y) * (orig_upper_z - orig_lower_z);
    float new_volume = (new_upper_x - new_lower_x) * (new_upper_y - new_lower_y) * (new_upper_z - new_lower_z);
    g_fp16_bbox_stats.total_volume_expansion += (new_volume - orig_volume);
}

// 50%膨胀函数：将bounding box在每个维度上膨胀50%
static inline void expand_bbox_50_percent(
    float orig_lower_x, float orig_upper_x,
    float orig_lower_y, float orig_upper_y, 
    float orig_lower_z, float orig_upper_z,
    float* new_lower_x, float* new_upper_x,
    float* new_lower_y, float* new_upper_y,
    float* new_lower_z, float* new_upper_z) {
    
    // 对每个维度执行50%膨胀
    // 1. 计算中心坐标 c = (min + max) / 2
    // 2. 计算尺寸 l = max - min  
    // 3. 计算单向膨胀量 p = l/2 * (1 + 0.5) = l/2 * 1.5 = l * 0.75
    // 4. 更新 min = c - p, max = c + p
    
    // X维度
    float center_x = (orig_lower_x + orig_upper_x) * 0.5f;
    float size_x = orig_upper_x - orig_lower_x;
    float expansion_x = size_x * 0.75f;  // l * 0.75 = l/2 * 1.5
    *new_lower_x = center_x - expansion_x;
    *new_upper_x = center_x + expansion_x;
    
    // Y维度
    float center_y = (orig_lower_y + orig_upper_y) * 0.5f;
    float size_y = orig_upper_y - orig_lower_y;
    float expansion_y = size_y * 0.75f;
    *new_lower_y = center_y - expansion_y;
    *new_upper_y = center_y + expansion_y;
    
    // Z维度
    float center_z = (orig_lower_z + orig_upper_z) * 0.5f;
    float size_z = orig_upper_z - orig_lower_z;
    float expansion_z = size_z * 0.75f;
    *new_lower_z = center_z - expansion_z;
    *new_upper_z = center_z + expansion_z;
    
    // 健全性检查：确保边界有效
    assert(*new_lower_x <= *new_upper_x);
    assert(*new_lower_y <= *new_upper_y);
    assert(*new_lower_z <= *new_upper_z);
}

// 50%膨胀统计信息结构
struct bbox_expansion_stats {
    unsigned long total_boxes_processed;
    float total_volume_expansion;
    float avg_expansion_factor;
};

extern struct bbox_expansion_stats g_bbox_expansion_stats;

// 50%膨胀统计函数
static inline void update_bbox_expansion_stats(
    float orig_lower_x, float orig_upper_x,
    float orig_lower_y, float orig_upper_y,
    float orig_lower_z, float orig_upper_z,
    float new_lower_x, float new_upper_x,
    float new_lower_y, float new_upper_y,
    float new_lower_z, float new_upper_z) {
    
    g_bbox_expansion_stats.total_boxes_processed++;
    
    float orig_volume = (orig_upper_x - orig_lower_x) * (orig_upper_y - orig_lower_y) * (orig_upper_z - orig_lower_z);
    float new_volume = (new_upper_x - new_lower_x) * (new_upper_y - new_lower_y) * (new_upper_z - new_lower_z);
    
    if (orig_volume > 0.0f) {
        float expansion_factor = new_volume / orig_volume;
        g_bbox_expansion_stats.avg_expansion_factor = 
            (g_bbox_expansion_stats.avg_expansion_factor * (g_bbox_expansion_stats.total_boxes_processed - 1) + expansion_factor) / 
            g_bbox_expansion_stats.total_boxes_processed;
    }
    
    g_bbox_expansion_stats.total_volume_expansion += (new_volume - orig_volume);
}

// 启用/禁用FP16量化的全局开关
extern int g_enable_fp16_bbox_quantization;
// 启用/禁用50%膨胀的全局开关
extern int g_enable_bbox_50_expansion;

#endif // FP16_BBOX_QUANTIZATION_H
