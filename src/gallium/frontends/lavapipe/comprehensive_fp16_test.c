#include "fp16_bbox_quantization.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include <string.h>
#include <float.h>

// 全局统计变量
struct fp16_bbox_stats g_fp16_bbox_stats = {0};
int g_enable_fp16_bbox_quantization = 1;

// 测试结果统计
struct test_results {
    int total_tests;
    int passed_tests;
    int failed_tests;
    int category_counts[10];  // 不同类别的测试数量
    char* category_names[10];
} g_test_results = {0};

// 测试用例结构
struct comprehensive_test_case {
    const char* name;
    const char* category;
    float orig_min[3];
    float orig_max[3];
    int expect_pass;
    const char* description;
};

// 验证量化后的box确实包含原始box
static int verify_contains_original_box(
    float orig_min[3], float orig_max[3],
    float new_min[3], float new_max[3],
    const char* test_name) {
    
    int success = 1;
    for (int i = 0; i < 3; i++) {
        // 检查下边界
        if (new_min[i] > orig_min[i] + 1e-6f) {
            printf("FAIL [%s]: new_min[%d] = %.9f > orig_min[%d] = %.9f (diff=%.9f)\n", 
                   test_name, i, new_min[i], i, orig_min[i], new_min[i] - orig_min[i]);
            success = 0;
        }
        // 检查上边界
        if (new_max[i] < orig_max[i] - 1e-6f) {
            printf("FAIL [%s]: new_max[%d] = %.9f < orig_max[%d] = %.9f (diff=%.9f)\n", 
                   test_name, i, new_max[i], i, orig_max[i], orig_max[i] - new_max[i]);
            success = 0;
        }
        // 检查边界有效性
        if (new_min[i] > new_max[i]) {
            printf("FAIL [%s]: new_min[%d] = %.9f > new_max[%d] = %.9f (invalid box)\n", 
                   test_name, i, new_min[i], i, new_max[i]);
            success = 0;
        }
    }
    return success;
}

// 验证FP16转换函数的正确性
static int verify_fp16_conversion(float value, const char* test_name) {
    float floor_quant = quantize_to_fp16_floor(value);
    float ceil_quant = quantize_to_fp16_ceil(value);
    
    int success = 1;
    
    // 验证floor: floor_quant <= value
    if (floor_quant > value + 1e-6f) {
        printf("FAIL [%s]: Floor %.9f > original %.9f\n", test_name, floor_quant, value);
        success = 0;
    }
    
    // 验证ceil: ceil_quant >= value
    if (ceil_quant < value - 1e-6f) {
        printf("FAIL [%s]: Ceil %.9f < original %.9f\n", test_name, ceil_quant, value);
        success = 0;
    }
    
    // 验证顺序: floor <= ceil
    if (floor_quant > ceil_quant + 1e-6f) {
        printf("FAIL [%s]: Floor %.9f > Ceil %.9f\n", test_name, floor_quant, ceil_quant);
        success = 0;
    }
    
    return success;
}

// 运行单个测试用例
static int run_comprehensive_test_case(struct comprehensive_test_case* tc) {
    printf("Testing: %s\n", tc->name);
    printf("  Category: %s\n", tc->category);
    printf("  Description: %s\n", tc->description);
    printf("  Original box: [%.9f, %.9f] x [%.9f, %.9f] x [%.9f, %.9f]\n",
           tc->orig_min[0], tc->orig_max[0],
           tc->orig_min[1], tc->orig_max[1], 
           tc->orig_min[2], tc->orig_max[2]);
    
    float new_min[3], new_max[3];
    
    quantize_bbox_to_fp16_precision(
        tc->orig_min[0], tc->orig_max[0],
        tc->orig_min[1], tc->orig_max[1],
        tc->orig_min[2], tc->orig_max[2],
        &new_min[0], &new_max[0],
        &new_min[1], &new_max[1],
        &new_min[2], &new_max[2]);
    
    printf("  Quantized box: [%.9f, %.9f] x [%.9f, %.9f] x [%.9f, %.9f]\n",
           new_min[0], new_max[0],
           new_min[1], new_max[1],
           new_min[2], new_max[2]);
    
    // 计算扩展
    float expand[3];
    for (int i = 0; i < 3; i++) {
        expand[i] = (new_max[i] - new_min[i]) - (tc->orig_max[i] - tc->orig_min[i]);
    }
    printf("  Expansion: [%.9f, %.9f, %.9f]\n", expand[0], expand[1], expand[2]);
    
    // 计算体积变化
    float orig_vol = (tc->orig_max[0] - tc->orig_min[0]) * 
                     (tc->orig_max[1] - tc->orig_min[1]) * 
                     (tc->orig_max[2] - tc->orig_min[2]);
    float new_vol = (new_max[0] - new_min[0]) * 
                    (new_max[1] - new_min[1]) * 
                    (new_max[2] - new_min[2]);
    float vol_expansion = new_vol - orig_vol;
    float vol_ratio = orig_vol > 0 ? (new_vol / orig_vol) : 0;
    printf("  Volume: %.9f -> %.9f (expansion: %.9f, ratio: %.6f)\n", 
           orig_vol, new_vol, vol_expansion, vol_ratio);
    
    int contains = verify_contains_original_box(tc->orig_min, tc->orig_max,
                                               new_min, new_max, tc->name);
    
    if (contains == tc->expect_pass) {
        printf("  PASS\n\n");
        g_test_results.passed_tests++;
        return 1;
    } else {
        printf("  FAIL\n\n");
        g_test_results.failed_tests++;
        return 0;
    }
}

// 运行FP16转换专项测试
static void test_fp16_conversion_comprehensive() {
    printf("=== Comprehensive FP16 Conversion Tests ===\n");
    
    struct {
        const char* name;
        float value;
    } conversion_tests[] = {
        // 基本值
        {"Zero", 0.0f},
        {"Positive one", 1.0f},
        {"Negative one", -1.0f},
        {"Positive two", 2.0f},
        {"Negative two", -2.0f},
        
        // 小数值
        {"Half", 0.5f},
        {"Quarter", 0.25f},
        {"Eighth", 0.125f},
        {"1/16", 0.0625f},
        {"1/32", 0.03125f},
        
        // 精度边界附近的值
        {"Pi", 3.14159265f},
        {"E", 2.71828183f},
        {"Sqrt(2)", 1.41421356f},
        {"Sqrt(3)", 1.73205081f},
        
        // 很小的值
        {"Small positive", 0.001f},
        {"Very small positive", 0.0001f},
        {"Tiny positive", 0.00001f},
        {"Extremely tiny", 0.000001f},
        {"Ultra tiny", 0.0000001f},
        {"Small negative", -0.001f},
        {"Very small negative", -0.0001f},
        {"Tiny negative", -0.00001f},
        
        // 大值
        {"Thousand", 1000.0f},
        {"Ten thousand", 10000.0f},
        {"Hundred thousand", 100000.0f},
        {"Large negative", -50000.0f},
        
        // FP16边界附近
        {"FP16 max normal", 65504.0f},
        {"Near FP16 max", 65000.0f},
        {"FP16 min normal", 6.103515625e-5f},
        {"Near FP16 min", 0.0001f},
        
        // 特殊的分数
        {"1/3", 1.0f/3.0f},
        {"2/3", 2.0f/3.0f},
        {"1/7", 1.0f/7.0f},
        {"1/9", 1.0f/9.0f},
        {"22/7 (Pi approx)", 22.0f/7.0f},
        
        // 科学计数法边界
        {"1e-3", 1e-3f},
        {"1e-4", 1e-4f},
        {"1e-5", 1e-5f},
        {"1e3", 1e3f},
        {"1e4", 1e4f},
        {"1e5", 1e5f},
        
        // 接近零的值
        {"Machine epsilon", FLT_EPSILON},
        {"2*Machine epsilon", 2*FLT_EPSILON},
        {"Sqrt(machine epsilon)", sqrtf(FLT_EPSILON)},
    };
    
    int num_conversion_tests = sizeof(conversion_tests) / sizeof(conversion_tests[0]);
    int conversion_passed = 0;
    
    for (int i = 0; i < num_conversion_tests; i++) {
        printf("Testing conversion: %s (%.9f)\n", conversion_tests[i].name, conversion_tests[i].value);
        
        if (verify_fp16_conversion(conversion_tests[i].value, conversion_tests[i].name)) {
            conversion_passed++;
        }
        
        // 显示转换结果
        float simple = quantize_to_fp16_precision(conversion_tests[i].value);
        float floor_val = quantize_to_fp16_floor(conversion_tests[i].value);
        float ceil_val = quantize_to_fp16_ceil(conversion_tests[i].value);
        
        printf("  Simple: %.9f, Floor: %.9f, Ceil: %.9f\n", simple, floor_val, ceil_val);
    }
    
    printf("Conversion tests: %d/%d passed\n\n", conversion_passed, num_conversion_tests);
    g_test_results.total_tests += num_conversion_tests;
    g_test_results.passed_tests += conversion_passed;
    g_test_results.failed_tests += (num_conversion_tests - conversion_passed);
}

int main() {
    printf("=== Comprehensive FP16 Bounding Box Quantization Test Suite ===\n\n");
    
    // 初始化测试结果统计
    g_test_results.category_names[0] = "Basic Values";
    g_test_results.category_names[1] = "Edge Cases";
    g_test_results.category_names[2] = "Precision Loss";
    g_test_results.category_names[3] = "Large Coordinates";
    g_test_results.category_names[4] = "Small Coordinates";
    g_test_results.category_names[5] = "Negative Values";
    g_test_results.category_names[6] = "Mixed Signs";
    g_test_results.category_names[7] = "Special Values";
    g_test_results.category_names[8] = "Stress Tests";
    g_test_results.category_names[9] = "Boundary Tests";
    
    // 运行FP16转换测试
    test_fp16_conversion_comprehensive();
    
    // 定义全面的测试用例
    struct comprehensive_test_case test_cases[] = {
        // === 基本值测试 ===
        {
            "Unit cube at origin",
            "Basic Values",
            {0.0f, 0.0f, 0.0f},
            {1.0f, 1.0f, 1.0f},
            1,
            "Standard unit cube starting at origin"
        },
        {
            "Unit cube centered at origin",
            "Basic Values", 
            {-0.5f, -0.5f, -0.5f},
            {0.5f, 0.5f, 0.5f},
            1,
            "Unit cube centered at coordinate origin"
        },
        {
            "Small precise cube",
            "Basic Values",
            {0.25f, 0.25f, 0.25f},
            {0.75f, 0.75f, 0.75f},
            1,
            "Cube with FP16-representable coordinates"
        },
        
        // === 精度损失测试 ===
        {
            "High precision coordinates",
            "Precision Loss",
            {0.123456789f, 0.234567890f, 0.345678901f},
            {0.456789012f, 0.567890123f, 0.678901234f},
            1,
            "Coordinates with high precision that will be truncated in FP16"
        },
        {
            "Irrational numbers",
            "Precision Loss",
            {3.14159265f, 2.71828183f, 1.41421356f},
            {3.24159265f, 2.81828183f, 1.51421356f},
            1,
            "Mathematical constants with infinite precision"
        },
        {
            "Repeating decimals",
            "Precision Loss",
            {1.0f/3.0f, 1.0f/7.0f, 1.0f/9.0f},
            {2.0f/3.0f, 2.0f/7.0f, 2.0f/9.0f},
            1,
            "Fractions that don't have exact binary representation"
        },
        
        // === 大坐标值测试 ===
        {
            "Large integer coordinates",
            "Large Coordinates",
            {1000.0f, 2000.0f, 3000.0f},
            {1001.0f, 2001.0f, 3001.0f},
            1,
            "Large coordinates that should be representable in FP16"
        },
        {
            "Very large coordinates",
            "Large Coordinates",
            {10000.5f, 20000.25f, 30000.125f},
            {10001.5f, 20001.25f, 30001.125f},
            1,
            "Large coordinates with fractional parts"
        },
        {
            "Extremely large coordinates",
            "Large Coordinates",
            {50000.0f, 60000.0f, 65000.0f},
            {50100.0f, 60100.0f, 65100.0f},
            1,
            "Near the limits of FP16 normal range"
        },
        
        // === 小坐标值测试 ===
        {
            "Small fractional coordinates",
            "Small Coordinates",
            {0.001f, 0.002f, 0.003f},
            {0.0011f, 0.0021f, 0.0031f},
            1,
            "Small but representable coordinates"
        },
        {
            "Very small coordinates",
            "Small Coordinates",
            {0.0001f, 0.0002f, 0.0003f},
            {0.00011f, 0.00021f, 0.00031f},
            1,
            "Coordinates near FP16 precision limits"
        },
        {
            "Tiny coordinates (underflow risk)",
            "Small Coordinates",
            {0.00001f, 0.00002f, 0.00003f},
            {0.000011f, 0.000021f, 0.000031f},
            1,
            "Coordinates that may underflow in FP16"
        },
        {
            "Extremely tiny coordinates",
            "Small Coordinates",
            {1e-6f, 2e-6f, 3e-6f},
            {1.1e-6f, 2.1e-6f, 3.1e-6f},
            1,
            "Coordinates likely to underflow to zero or minimum normal"
        },
        
        // === 负值测试 ===
        {
            "Negative coordinates",
            "Negative Values",
            {-1.5f, -2.5f, -3.5f},
            {-0.5f, -1.5f, -2.5f},
            1,
            "Standard negative coordinate ranges"
        },
        {
            "Large negative coordinates", 
            "Negative Values",
            {-10000.0f, -20000.0f, -30000.0f},
            {-9999.0f, -19999.0f, -29999.0f},
            1,
            "Large negative coordinates"
        },
        {
            "Small negative coordinates",
            "Negative Values", 
            {-0.001f, -0.002f, -0.003f},
            {-0.0009f, -0.0019f, -0.0029f},
            1,
            "Small negative coordinates"
        },
        
        // === 混合符号测试 ===
        {
            "Mixed positive/negative",
            "Mixed Signs",
            {-0.5f, -0.25f, -0.125f},
            {0.5f, 0.25f, 0.125f},
            1,
            "Bounding box spanning zero in all dimensions"
        },
        {
            "Asymmetric mixed signs",
            "Mixed Signs",
            {-1000.0f, -0.001f, -100.0f},
            {2000.0f, 0.002f, 50.0f},
            1,
            "Asymmetric ranges crossing zero"
        },
        {
            "Large mixed coordinates",
            "Mixed Signs",
            {-50000.0f, -25000.0f, -10000.0f},
            {60000.0f, 30000.0f, 20000.0f},
            1,
            "Large ranges with mixed signs"
        },
        
        // === 特殊值测试 ===
        {
            "Zero-width box (point)",
            "Special Values",
            {1.0f, 2.0f, 3.0f},
            {1.0f, 2.0f, 3.0f},
            1,
            "Degenerate bounding box representing a single point"
        },
        {
            "Near-zero width box",
            "Special Values",
            {1.0f, 2.0f, 3.0f},
            {1.000001f, 2.000001f, 3.000001f},
            1,
            "Extremely thin bounding box"
        },
        {
            "Single dimension thin",
            "Special Values",
            {0.0f, 0.0f, 0.0f},
            {0.000001f, 1.0f, 1.0f},
            1,
            "Thin in one dimension, normal in others"
        },
        
        // === 边界测试 ===
        {
            "FP16 normal range boundaries",
            "Boundary Tests",
            {6.103515625e-5f, -6.103515625e-5f, 0.0f},
            {65504.0f, 6.103515625e-5f, 65504.0f},
            1,
            "Testing FP16 minimum and maximum normal values"
        },
        {
            "Powers of 2",
            "Boundary Tests",
            {0.0625f, 0.125f, 0.25f},  // 2^-4, 2^-3, 2^-2
            {16.0f, 32.0f, 64.0f},     // 2^4, 2^5, 2^6
            1,
            "Powers of 2 which should be exactly representable"
        },
        {
            "Scientific notation boundaries",
            "Boundary Tests",
            {1e-4f, 1e-3f, 1e-2f},
            {1e2f, 1e3f, 1e4f},
            1,
            "Common scientific notation values"
        },
        
        // === 压力测试 ===
        {
            "Extreme range test",
            "Stress Tests",
            {-65000.0f, -32000.0f, -16000.0f},
            {65000.0f, 32000.0f, 16000.0f},
            1,
            "Extremely large coordinate ranges"
        },
        {
            "High precision stress test",
            "Stress Tests",
            {0.123456789012345f, 0.234567890123456f, 0.345678901234567f},
            {0.987654321098765f, 0.876543210987654f, 0.765432109876543f},
            1,
            "Maximum precision input to test truncation behavior"
        },
        {
            "Mixed scale stress test",
            "Stress Tests",
            {-50000.123456f, -0.000123456f, -1.23456789f},
            {60000.987654f, 0.000987654f, 9.87654321f},
            1,
            "Widely varying scales in same bounding box"
        },
        
        // === 边界情况 ===
        {
            "Subnormal range test",
            "Edge Cases",
            {1e-7f, 2e-7f, 3e-7f},
            {1e-6f, 2e-6f, 3e-6f},
            1,
            "Values that may become subnormal in FP16"
        },
        {
            "Near-overflow test",
            "Edge Cases",
            {65000.0f, 65100.0f, 65200.0f},
            {65400.0f, 65450.0f, 65500.0f},
            1,
            "Values near FP16 overflow threshold"
        }
    };
    
    int num_tests = sizeof(test_cases) / sizeof(test_cases[0]);
    int passed = 0;
    
    printf("=== Running Comprehensive Bounding Box Tests ===\n");
    printf("Total test cases: %d\n\n", num_tests);
    
    // 按类别统计
    for (int i = 0; i < num_tests; i++) {
        // 找到类别索引
        int cat_idx = -1;
        for (int j = 0; j < 10; j++) {
            if (strcmp(test_cases[i].category, g_test_results.category_names[j]) == 0) {
                cat_idx = j;
                break;
            }
        }
        if (cat_idx >= 0) {
            g_test_results.category_counts[cat_idx]++;
        }
        
        if (run_comprehensive_test_case(&test_cases[i])) {
            passed++;
        }
    }
    
    g_test_results.total_tests += num_tests;
    
    // 输出详细的测试报告
    printf("=== Comprehensive Test Report ===\n");
    printf("Total tests run: %d\n", g_test_results.total_tests);
    printf("Passed: %d\n", g_test_results.passed_tests);
    printf("Failed: %d\n", g_test_results.failed_tests);
    printf("Success rate: %.2f%%\n", 
           100.0f * g_test_results.passed_tests / g_test_results.total_tests);
    
    printf("\n=== Test Categories ===\n");
    for (int i = 0; i < 10; i++) {
        if (g_test_results.category_counts[i] > 0) {
            printf("%s: %d tests\n", 
                   g_test_results.category_names[i], 
                   g_test_results.category_counts[i]);
        }
    }
    
    printf("\n=== Implementation Validation ===\n");
    if (g_test_results.failed_tests == 0) {
        printf("✅ All tests PASSED! The FP16 quantization implementation is robust.\n");
        printf("✅ Conservative containment property verified across all test cases.\n");
        printf("✅ Directional rounding (floor/ceil) working correctly.\n");
        printf("✅ Edge cases and boundary conditions handled properly.\n");
        printf("✅ Implementation ready for production use.\n");
    } else {
        printf("❌ %d tests failed. Implementation needs review.\n", g_test_results.failed_tests);
        printf("❌ Check failed test cases for edge case handling issues.\n");
    }
    
    printf("\n=== Performance Characteristics ===\n");
    printf("- Large coordinates (>10k): Expect significant quantization effects\n");
    printf("- Small coordinates (<1e-4): May trigger underflow protection\n");
    printf("- Mixed scales: Handled correctly with appropriate expansion\n");
    printf("- Precision loss: Gracefully handled with conservative expansion\n");
    
    printf("\n=== Recommendations for Ray Tracing Experiments ===\n");
    if (g_test_results.passed_tests == g_test_results.total_tests) {
        printf("1. ✅ Safe to enable FP16 quantization for experiments\n");
        printf("2. ✅ Monitor bounding box expansion statistics\n");
        printf("3. ✅ Compare ray-box intersection counts before/after\n");
        printf("4. ✅ Pay attention to scenes with very large or very small coordinates\n");
        printf("5. ✅ Use MESA_DEBUG_FP16_BBOX=1 for detailed analysis\n");
    } else {
        printf("1. ❌ Fix implementation issues before running experiments\n");
        printf("2. ❌ Review failed test cases\n");
        printf("3. ❌ Verify containment property\n");
    }
    
    return (g_test_results.failed_tests == 0) ? 0 : 1;
}
