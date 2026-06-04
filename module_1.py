"""
模块A：停车位占用检测
流程：预处理→边缘检测→形态学→分割→频域→决策
采用级联判断：每步独立判断，高置信度时直接输出，否则交给下一步
"""

import os
import random
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 配置
BASE_DIR = 'data/pklotyolo/train'
IMG_DIR = os.path.join(BASE_DIR, 'images')
LABEL_DIR = os.path.join(BASE_DIR, 'labelTxt')
OUT_DIR = 'output/module_1'

for sub in ['original', 'final_result', 'evaluation', 'intermediate']:
    os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)

# 频域滤波器
def ideal_lowpass(shape, cutoff=40):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    X, Y = np.ogrid[:rows, :cols]
    return (np.sqrt((X - crow)**2 + (Y - ccol)**2) <= cutoff).astype(np.float32)


def gaussian_lowpass(shape, cutoff=40):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    X, Y = np.ogrid[:rows, :cols]
    D2 = (X - crow)**2 + (Y - ccol)**2
    return np.exp(-D2 / (2 * cutoff**2)).astype(np.float32)


def apply_lowpass(gray, filter_type='ideal', cutoff=40):
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    mask = ideal_lowpass(gray.shape, cutoff) if filter_type == 'ideal' else gaussian_lowpass(gray.shape, cutoff)
    fshift_f = fshift * mask
    f_ishift = np.fft.ifftshift(fshift_f)
    return np.clip(np.abs(np.fft.ifft2(f_ishift)), 0, 255).astype(np.uint8)


def calc_high_energy_ratio(img):
    """计算高频能量占比"""
    f = np.fft.fft2(img.astype(np.float32))
    fshift = np.fft.fftshift(f)
    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2
    Y, X = np.ogrid[:rows, :cols]
    D = np.sqrt((X - ccol)**2 + (Y - crow)**2)
    cutoff = min(crow, ccol) * 0.25
    high_mask = (D > cutoff).astype(np.float32)
    total = np.sum(np.abs(fshift)) + 1e-8
    return np.sum(np.abs(fshift) * high_mask) / total

# 标签解析
def parse_label(txt_path):
    """解析PKLot标签"""
    spaces = []
    if not os.path.exists(txt_path):
        return spaces
    with open(txt_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            coords = []
            label_name = None
            for p in parts:
                try:
                    float(p)
                    coords.append(float(p))
                except ValueError:
                    label_name = p
                    break
            if len(coords) < 8:
                continue
            pts = np.array([[int(coords[i]), int(coords[i+1])] for i in range(0, 8, 2)])
            occupied = 'occupied' in label_name.lower() if label_name else False
            x, y, w, h = cv2.boundingRect(pts)
            spaces.append({
                'occupied': occupied,
                'polygon': pts,
                'bbox': (x, y, w, h)
            })
    return spaces

# 级联判断占用检测
def detect_occupancy(roi_gray, mask=None):
    """
    级联判断：①预处理 → ②边缘检测 → ③形态学 → ④分割 → ⑤频域
    返回: (is_occupied, confidence, stage, inter_images)
    """
    if roi_gray is None or roi_gray.size == 0:
        return False, 0.0, "输入无效", {}

    total_area = np.count_nonzero(mask) if mask is not None else roi_gray.size
    inter = {}

    # 图像预处理判断
    gray = roi_gray.copy()
    equ = cv2.equalizeHist(gray)
    gauss = cv2.GaussianBlur(equ, (5, 5), 0)
    mean_blur = cv2.blur(equ, (5, 5))

    gauss_edges = cv2.Canny(gauss, 40, 120)
    mean_edges = cv2.Canny(mean_blur, 40, 120)
    if mask is not None:
        gauss_edges = cv2.bitwise_and(gauss_edges, gauss_edges, mask=mask)
        mean_edges = cv2.bitwise_and(mean_edges, mean_edges, mask=mask)

    gauss_density = np.count_nonzero(gauss_edges) / total_area if total_area > 0 else 0
    mean_density = np.count_nonzero(mean_edges) / total_area if total_area > 0 else 0

    inter['preprocess'] = {'gray': gray, 'equ': equ, 'gauss': gauss, 'mean_blur': mean_blur}

    # 第1级：预处理（高斯密度 < 0.20 且 均值密度 < 0.19 → 占用）
    if gauss_density < 0.20 and mean_density < 0.19:
        return True, 0.92, "Pre", inter
    elif gauss_density > 0.24 and mean_density > 0.21:
        return False, 0.92, "Pre", inter

    # 边缘检测判断
    canny = cv2.Canny(gauss, 50, 150)
    sobelx = cv2.convertScaleAbs(cv2.Sobel(gauss, cv2.CV_16S, 1, 0, ksize=3))
    sobely = cv2.convertScaleAbs(cv2.Sobel(gauss, cv2.CV_16S, 0, 1, ksize=3))
    sobel_mag = cv2.addWeighted(sobelx, 0.5, sobely, 0.5, 0)

    if mask is not None:
        canny = cv2.bitwise_and(canny, canny, mask=mask)
        sobel_mag = cv2.bitwise_and(sobel_mag, sobel_mag, mask=mask)

    canny_density = np.count_nonzero(canny) / total_area if total_area > 0 else 0
    sobel_density = np.count_nonzero(sobel_mag > 50) / total_area if total_area > 0 else 0

    inter['edge'] = {'canny': canny, 'sobelx': sobelx, 'sobely': sobely, 'sobel_mag': sobel_mag}

    # 第2级：边缘检测（Canny密度 < 0.19 → 占用）
    if canny_density < 0.19:
        return True, 0.85, "Edge", inter
    elif canny_density > 0.23:
        return False, 0.85, "Edge", inter

    # 形态学处理判断
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(canny, cv2.MORPH_CLOSE, kernel_close)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    clean = np.zeros_like(opened)
    valid_count = 0
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 30:
            clean[labels == i] = 255
            valid_count += 1

    morph_density = np.count_nonzero(clean) / total_area if total_area > 0 else 0
    inter['morphology'] = {'closed': closed, 'opened': opened, 'clean': clean}

    # 第3级：形态学（处理后密度 < 0.46 → 占用）
    if morph_density < 0.46:
        return True, 0.78, "Morph", inter
    elif morph_density > 0.64:
        return False, 0.78, "Morph", inter

    # 图像分割判断
    _, fixed_bin = cv2.threshold(gauss, 127, 255, cv2.THRESH_BINARY)
    _, otsu_bin = cv2.threshold(gauss, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if mask is not None:
        fixed_bin = cv2.bitwise_and(fixed_bin, fixed_bin, mask=mask)
        otsu_bin = cv2.bitwise_and(otsu_bin, otsu_bin, mask=mask)

    fixed_ratio = np.count_nonzero(fixed_bin) / total_area if total_area > 0 else 0
    otsu_ratio = np.count_nonzero(otsu_bin) / total_area if total_area > 0 else 0

    inter['segment'] = {'fixed_bin': fixed_bin, 'otsu_bin': otsu_bin}

    # 第4级：分割（固定占比 < 0.49 且 Otsu < 0.48 → 占用）
    if fixed_ratio < 0.49 and otsu_ratio < 0.48:
        return True, 0.70, "Seg", inter
    elif fixed_ratio > 0.54 and otsu_ratio > 0.56:
        return False, 0.70, "Seg", inter

    # 频域处理判断
    ideal_lp = apply_lowpass(gray, 'ideal', 40)
    gauss_lp = apply_lowpass(gray, 'gaussian', 40)

    orig_high = calc_high_energy_ratio(gray)
    ideal_high = calc_high_energy_ratio(ideal_lp)
    gauss_high = calc_high_energy_ratio(gauss_lp)

    ideal_reduction = orig_high - ideal_high
    gauss_reduction = orig_high - gauss_high

    f = np.fft.fft2(gray.astype(np.float32))
    mag = np.log(np.abs(np.fft.fftshift(f)) + 1)
    inter['frequency'] = {'spectrum': mag.astype(np.uint8), 'ideal_lp': ideal_lp, 'gauss_lp': gauss_lp}

    # 第5级：频域兜底
    if ideal_reduction > 0.06 and gauss_reduction > 0.06:
        return True, 0.60, "Freq", inter
    else:
        return False, 0.60, "Freq", inter


# 单张图像完整处理
def process_single_image(img_name):
    """处理单张图像，使用级联判断，全图展示中间结果"""
    img_path = os.path.join(IMG_DIR, img_name)
    label_path = os.path.join(LABEL_DIR, img_name.replace('.jpg', '.txt'))

    img = cv2.imread(img_path)
    if img is None:
        return None

    h, w = img.shape[:2]
    spaces = parse_label(label_path)
    if not spaces:
        return None

    name = img_name.replace('.jpg', '')
    img_dir = os.path.join(OUT_DIR, 'intermediate', name)
    os.makedirs(img_dir, exist_ok=True)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    equ = cv2.equalizeHist(gray)
    gauss = cv2.GaussianBlur(equ, (5, 5), 0)
    mean_blur = cv2.blur(equ, (5, 5))

    # 保存原图
    cv2.imwrite(os.path.join(OUT_DIR, 'original', img_name), img)

    # 1. 全图预处理对比
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, im, t in zip(axes, [gray, equ, gauss, mean_blur],
                         ['原始灰度', '直方图均衡化', '高斯滤波', '均值滤波']):
        ax.imshow(im, cmap='gray'); ax.set_title(t, fontsize=12); ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, '1_preprocess.png'), dpi=150)
    plt.close()

    # 2. 全图边缘检测对比
    edges_canny = cv2.Canny(gauss, 50, 150)
    sobelx = cv2.convertScaleAbs(cv2.Sobel(gauss, cv2.CV_16S, 1, 0, ksize=3))
    sobely = cv2.convertScaleAbs(cv2.Sobel(gauss, cv2.CV_16S, 0, 1, ksize=3))

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    axes[0].imshow(gauss, cmap='gray'); axes[0].set_title('高斯滤波后', fontsize=12)
    axes[1].imshow(edges_canny, cmap='gray'); axes[1].set_title('Canny', fontsize=12)
    axes[2].imshow(sobelx, cmap='gray'); axes[2].set_title('Sobel X', fontsize=12)
    axes[3].imshow(sobely, cmap='gray'); axes[3].set_title('Sobel Y', fontsize=12)
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, '2_edge_compare.png'), dpi=150)
    plt.close()

    # 3. 全图形态学处理展示
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges_canny, cv2.MORPH_CLOSE, kernel_close)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)

    # 面积过滤
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    clean = np.zeros_like(opened)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 30:
            clean[labels == i] = 255

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    axes[0].imshow(edges_canny, cmap='gray');
    axes[0].set_title('Canny边缘', fontsize=12)
    axes[1].imshow(closed, cmap='gray');
    axes[1].set_title('闭运算(5×5)', fontsize=12)
    axes[2].imshow(opened, cmap='gray');
    axes[2].set_title('开运算(3×3)', fontsize=12)
    axes[3].imshow(clean, cmap='gray');
    axes[3].set_title('面积过滤(<30px)', fontsize=12)
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, '3_morphology.png'), dpi=150)
    plt.close()

    # 4. 全图分割对比
    _, fixed_bin = cv2.threshold(gauss, 127, 255, cv2.THRESH_BINARY)
    _, otsu_bin = cv2.threshold(gauss, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].imshow(gauss, cmap='gray'); axes[0].set_title('高斯滤波后', fontsize=12)
    axes[1].imshow(fixed_bin, cmap='gray'); axes[1].set_title('固定阈值(127)', fontsize=12)
    axes[2].imshow(otsu_bin, cmap='gray'); axes[2].set_title('Otsu', fontsize=12)
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, '4_segment_compare.png'), dpi=150)
    plt.close()

    # 5. 全图频域对比
    ideal_lp_full = apply_lowpass(gray, 'ideal', 40)
    gauss_lp_full = apply_lowpass(gray, 'gaussian', 40)
    f = np.fft.fft2(gray.astype(np.float32))
    mag = np.log(np.abs(np.fft.fftshift(f)) + 1)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    axes[0].imshow(mag, cmap='jet'); axes[0].set_title('频谱图', fontsize=12)
    axes[1].imshow(gray, cmap='gray'); axes[1].set_title('原图', fontsize=12)
    axes[2].imshow(ideal_lp_full, cmap='gray'); axes[2].set_title('理想低通(D0=40)', fontsize=12)
    axes[3].imshow(gauss_lp_full, cmap='gray'); axes[3].set_title('高斯低通(D0=40)', fontsize=12)
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, '5_freq_compare.png'), dpi=150)
    plt.close()

    # 6. 逐车位级联判断
    results = []

    for idx, sp in enumerate(spaces):
        px, py, pw, ph = sp['bbox']
        x1, y1 = max(0, px), max(0, py)
        x2, y2 = min(w, px + pw), min(h, py + ph)
        if x1 >= x2 or y1 >= y2:
            continue

        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        mask = np.zeros(roi.shape, dtype=np.uint8)
        local_poly = sp['polygon'] - [x1, y1]
        cv2.fillPoly(mask, [local_poly], 255)

        is_occupied, confidence, stage, inter = detect_occupancy(roi, mask)

        results.append({
            'id': idx,
            'true': sp['occupied'],
            'pred': is_occupied,
            'confidence': confidence,
            'stage': stage,
            'bbox': (x1, y1, x2 - x1, y2 - y1)
        })

    if not results:
        return None

    correct = sum(1 for r in results if r['true'] == r['pred'])
    accuracy = correct / len(results) if results else 0

    # 7. 最终结果图
    result_img = img.copy()
    for r in results:
        x, y, bw, bh = r['bbox']
        if r['pred']:
            color = (0, 0, 255)
            label = f"Occ({r['stage']})"
        else:
            color = (0, 255, 0)
            label = f"Free({r['stage']})"
        cv2.rectangle(result_img, (x, y), (x + bw, y + bh), color, 2)
        cv2.putText(result_img, label, (x, max(y - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 2)

    cv2.imwrite(os.path.join(OUT_DIR, 'final_result', img_name), result_img)

    # 8. 得分图
    fig, ax = plt.subplots(figsize=(12, 5))
    ids = [r['id'] for r in results]
    scores = [r['confidence'] for r in results]
    colors = ['red' if r['true'] else 'green' for r in results]
    ax.bar(ids, scores, color=colors, edgecolor='black', alpha=0.8)
    ax.set_xlabel('车位编号', fontsize=12)
    ax.set_ylabel('置信度', fontsize=12)
    ax.set_title(f'级联判断结果 | 准确率: {accuracy:.1%} ({correct}/{len(results)})', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, '6_scores.png'), dpi=150)
    plt.close()

    return {'name': name, 'accuracy': accuracy, 'results': results}

# 批量处理
def count_total_spaces(num_images=100):
    """
    统计测试集中车位总数、占用数和空闲数
    仅解析标签文件，不进行图像处理
    """
    all_imgs = [f for f in os.listdir(IMG_DIR) if f.endswith('.jpg')]
    random.seed(42)
    random.shuffle(all_imgs)
    test_imgs = all_imgs[:min(num_images, len(all_imgs))]

    total_spaces = 0
    occupied_spaces = 0
    empty_spaces = 0
    image_count = 0

    for img_name in test_imgs:
        label_path = os.path.join(LABEL_DIR, img_name.replace('.jpg', '.txt'))
        spaces = parse_label(label_path)
        if not spaces:
            continue
        image_count += 1
        for sp in spaces:
            total_spaces += 1
            if sp['occupied']:
                occupied_spaces += 1
            else:
                empty_spaces += 1

    print(f"\n车位总数统计（共 {image_count} 张图像）：")
    print(f"  总车位数: {total_spaces}")
    print(f"  占用车位: {occupied_spaces}")
    print(f"  空闲车位: {empty_spaces}")
    print(f"  占用率: {occupied_spaces/total_spaces*100:.1f}%\n")

    return total_spaces, occupied_spaces, empty_spaces


def batch_process(num_images=100):
    all_imgs = [f for f in os.listdir(IMG_DIR) if f.endswith('.jpg')]
    random.seed(42)
    random.shuffle(all_imgs)
    test_imgs = all_imgs[:min(num_images, len(all_imgs))]

    print(f"模块A：停车位占用检测")
    print(f"=" * 60)
    print(f"决策方式: 五级级联判断，低密度/低占比→占用，高密度/高占比→空闲")
    print(f"1、预处理: 高斯密度<0.20且均值密度<0.19→占用, >0.24且>0.21→空闲")
    print(f"2、边缘检测: Canny密度<0.19→占用, >0.23→空闲")
    print(f"3、形态学: 密度<0.46→占用, >0.64→空闲")
    print(f"4、分割: 固定占比<0.49且Otsu<0.48→占用, >0.54且>0.56→空闲")
    print(f"5、频域(兜底): 高频衰减>0.06→占用, 否则空闲")
    print(f"总图像: {len(test_imgs)} 张\n")

    total_spaces = 0
    total_correct = 0
    all_failures = []

    for i, img_name in enumerate(test_imgs):
        result = process_single_image(img_name)
        if result:
            for r in result['results']:
                total_spaces += 1
                if r['true'] == r['pred']:
                    total_correct += 1
                else:
                    all_failures.append((img_name, r))

        if (i + 1) % 10 == 0 or i == len(test_imgs) - 1:
            current_acc = total_correct / total_spaces if total_spaces > 0 else 0
            print(f"已测试 {i + 1}/{len(test_imgs)}，当前准确率: {current_acc:.3f}")

    overall_acc = total_correct / total_spaces if total_spaces > 0 else 0

    with open(os.path.join(OUT_DIR, 'evaluation', 'report.txt'), 'w', encoding='utf-8') as f:
        f.write("模块A 停车位占用检测报告（级联判断）\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"测试图像: {len(test_imgs)} 张\n")
        f.write(f"测试车位总数: {total_spaces}\n")
        f.write(f"正确检测: {total_correct}\n")
        f.write(f"准确率: {overall_acc:.4f}\n\n")
        f.write("决策机制: 五级级联判断（低密度/低占比=占用，因车辆表面平滑边缘少）\n\n")
        f.write("判断阈值:\n")
        f.write("1、预处理: 高斯密度<0.20且均值密度<0.19→占用, >0.24且>0.21→空闲\n")
        f.write("2、边缘检测: Canny密度<0.19→占用, >0.23→空闲\n")
        f.write("3、形态学: 处理后密度<0.46→占用, >0.64→空闲\n")
        f.write("4、分割: 固定阈值占比<0.49且Otsu<0.48→占用, >0.54且>0.56→空闲\n")
        f.write("5、频域(兜底): 理想/高斯低通高频衰减>0.06→占用\n\n")
        f.write("技术路线:\n")
        f.write("1、预处理: 灰度化、直方图均衡化、高斯滤波、均值滤波\n")
        f.write("2、边缘检测: Canny(50/150)、Sobel X/Y\n")
        f.write("3、形态学: 闭运算(5×5)、开运算(3×3)、面积过滤(<30px)\n")
        f.write("4、分割: 固定阈值(127)、Otsu\n")
        f.write("5、频域: 理想低通(D0=40)、高斯低通(D0=40)\n\n")
        f.write(f"失败案例 ({len(all_failures)} 个):\n")
        for img_name, r in all_failures[:30]:
            f.write(f"  {img_name} Space#{r['id']}: true={r['true']} pred={r['pred']} stage={r['stage']}\n")

    print(f"\n{'='*60}")
    print(f"测试集准确率: {overall_acc:.3f}")
    print(f"失败案例: {len(all_failures)} 个")
    print(f"结果保存至: {OUT_DIR}/")
    print(f"{'='*60}")

    return overall_acc
def gather_feature_statistics(img_list, num_samples=30):
    """
    统计前 num_samples 张图像中所有车位的特征分布。
    返回两个字典：
        occ_stats: 占用车位的特征统计 {特征名: 值列表}
        emp_stats: 空闲车位的特征统计 {特征名: 值列表}
    """
    # 初始化存储
    occ_stats = {
        'gauss': [], 'mean': [], 'canny': [], 'sobel': [],
        'morph': [], 'fixed': [], 'otsu': [],
        'ideal_reduction': [], 'gauss_reduction': []
    }
    emp_stats = {
        'gauss': [], 'mean': [], 'canny': [], 'sobel': [],
        'morph': [], 'fixed': [], 'otsu': [],
        'ideal_reduction': [], 'gauss_reduction': []
    }

    for img_name in img_list[:num_samples]:
        img_path = os.path.join(IMG_DIR, img_name)
        label_path = os.path.join(LABEL_DIR, img_name.replace('.jpg', '.txt'))
        img = cv2.imread(img_path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        spaces = parse_label(label_path)
        if not spaces:
            continue

        for sp in spaces:
            px, py, pw, ph = sp['bbox']
            x1, y1 = max(0, px), max(0, py)
            x2, y2 = min(w, px + pw), min(h, py + ph)
            if x1 >= x2 or y1 >= y2:
                continue

            roi = gray[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            # 创建多边形掩膜
            mask = np.zeros(roi.shape, dtype=np.uint8)
            local_poly = sp['polygon'] - [x1, y1]
            cv2.fillPoly(mask, [local_poly], 255)
            total_area = np.count_nonzero(mask)

            # ---- 预处理特征 ----
            equ = cv2.equalizeHist(roi)
            gauss = cv2.GaussianBlur(equ, (5, 5), 0)
            mean_blur = cv2.blur(equ, (5, 5))
            gauss_edges = cv2.Canny(gauss, 40, 120)
            mean_edges = cv2.Canny(mean_blur, 40, 120)
            if mask is not None:
                gauss_edges = cv2.bitwise_and(gauss_edges, gauss_edges, mask=mask)
                mean_edges = cv2.bitwise_and(mean_edges, mean_edges, mask=mask)
            gauss_d = np.count_nonzero(gauss_edges) / total_area if total_area > 0 else 0
            mean_d = np.count_nonzero(mean_edges) / total_area if total_area > 0 else 0

            # ---- 边缘检测特征 ----
            canny = cv2.Canny(gauss, 50, 150)
            sobel_mag = cv2.addWeighted(
                cv2.convertScaleAbs(cv2.Sobel(gauss, cv2.CV_16S, 1, 0, ksize=3)), 0.5,
                cv2.convertScaleAbs(cv2.Sobel(gauss, cv2.CV_16S, 0, 1, ksize=3)), 0.5, 0)
            if mask is not None:
                canny = cv2.bitwise_and(canny, canny, mask=mask)
                sobel_mag = cv2.bitwise_and(sobel_mag, sobel_mag, mask=mask)
            canny_d = np.count_nonzero(canny) / total_area if total_area > 0 else 0
            sobel_d = np.count_nonzero(sobel_mag > 50) / total_area if total_area > 0 else 0

            # ---- 形态学特征 ----
            closed = cv2.morphologyEx(canny, cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
            opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
            morph_d = np.count_nonzero(opened) / total_area if total_area > 0 else 0

            # ---- 分割特征 ----
            _, fixed = cv2.threshold(gauss, 127, 255, cv2.THRESH_BINARY)
            _, otsu = cv2.threshold(gauss, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if mask is not None:
                fixed = cv2.bitwise_and(fixed, fixed, mask=mask)
                otsu = cv2.bitwise_and(otsu, otsu, mask=mask)
            fixed_r = np.count_nonzero(fixed) / total_area if total_area > 0 else 0
            otsu_r = np.count_nonzero(otsu) / total_area if total_area > 0 else 0

            # ---- 频域衰减特征 ----
            ideal_lp = apply_lowpass(roi, 'ideal', 40)
            gauss_lp = apply_lowpass(roi, 'gaussian', 40)
            orig_high = calc_high_energy_ratio(roi)
            ideal_high = calc_high_energy_ratio(ideal_lp)
            gauss_high = calc_high_energy_ratio(gauss_lp)
            ideal_reduction = orig_high - ideal_high
            gauss_reduction = orig_high - gauss_high

            # 按占用/空闲存储
            target = occ_stats if sp['occupied'] else emp_stats
            target['gauss'].append(gauss_d)
            target['mean'].append(mean_d)
            target['canny'].append(canny_d)
            target['sobel'].append(sobel_d)
            target['morph'].append(morph_d)
            target['fixed'].append(fixed_r)
            target['otsu'].append(otsu_r)
            target['ideal_reduction'].append(ideal_reduction)
            target['gauss_reduction'].append(gauss_reduction)

    return occ_stats, emp_stats


def print_feature_report(occ_stats, emp_stats):
    """打印特征统计报告"""
    features = [
        ('高斯密度', 'gauss'),
        ('均值密度', 'mean'),
        ('Canny密度', 'canny'),
        ('Sobel密度', 'sobel'),
        ('形态学密度', 'morph'),
        ('固定阈值占比', 'fixed'),
        ('Otsu占比', 'otsu'),
        ('理想低通衰减', 'ideal_reduction'),
        ('高斯低通衰减', 'gauss_reduction'),
    ]
    print("\n========== 特征分布统计 ==========")
    for name, key in features:
        occ_arr = np.array(occ_stats[key])
        emp_arr = np.array(emp_stats[key])
        occ_mean, occ_std = np.mean(occ_arr), np.std(occ_arr)
        emp_mean, emp_std = np.mean(emp_arr), np.std(emp_arr)
        suggested = (occ_mean + emp_mean) / 2
        print(f"  {name}: 占用均值={occ_mean:.3f}±{occ_std:.3f}  "
              f"空闲均值={emp_mean:.3f}±{emp_std:.3f}  "
              f"建议阈值={suggested:.3f}")
    print("==================================\n")

if __name__ == '__main__':
    count_total_spaces(num_images=100)
    batch_process(num_images=100)
    all_imgs = [f for f in os.listdir(IMG_DIR) if f.endswith('.jpg')]
    random.seed(42)
    random.shuffle(all_imgs)
    test_imgs = all_imgs[:min(100, len(all_imgs))]

    occ_stats, emp_stats = gather_feature_statistics(test_imgs, num_samples=30)
    print_feature_report(occ_stats, emp_stats)