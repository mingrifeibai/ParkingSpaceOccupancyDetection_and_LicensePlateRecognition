# config.py
# 路径配置
BASE_DIR = "data/pklotyolo/train"
IMG_DIR = f"{BASE_DIR}/images"
LABEL_DIR = f"{BASE_DIR}/labelTxt"
CCPD_DIR = "data/ccpd"
OUT_DIR_A = "output/module_a"
OUT_DIR_B = "output/module_b"

# 模块A参数
EDGE_THRESHOLDS = [0.03, 0.05, 0.07, 0.09]  # 边缘密度阈值遍历
MORPH_KERNELS = [(3,3), (5,5), (7,3)]     # 形态学核对比
FREQ_LOW_CUTOFF = [30, 50, 70]       # 低通截止频率

# 模块B参数
FREQ_HIGH_CUTOFF = [20, 30, 40, 50]    # 高通截止频率
PLATE_ASPECT_RATIO = (2.2, 4.5)    # 车牌宽高比范围
MIN_PLATE_AREA = 1000       # 车牌最小面积