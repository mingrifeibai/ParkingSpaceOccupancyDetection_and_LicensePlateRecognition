"""
模块A：停车位占用检测
  1. 多边形掩膜精确ROI（避免背景干扰）
  2. 多特征融合（边缘密度+高频能量+局部方差+灰度均值）
  3. SVM分类器替代简单阈值
  4. 形态学参数优化
  5. 自适应预处理
必做项：
  预处理：灰度化、高斯滤波、均值滤波、直方图均衡化
  边缘检测：Canny、Sobel
  分割：固定阈值、Otsu阈值
  形态学：闭运算、开运算、面积过滤
  频域：理想低通、高斯低通
  可视化：每张图生成完整中间过程
"""

import os
import random
import cv2
import numpy as np
import pickle
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']

# 配置
BASE_DIR = 'data/pklotyolo/train'
IMG_DIR = os.path.join(BASE_DIR, 'images')
LABEL_DIR = os.path.join(BASE_DIR, 'labelTxt')
OUT_DIR = 'output/module_a'
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

for sub in ['original', 'preprocess', 'freq_compare', 'edge_compare',
            'segment_compare', 'morph_result', 'final_result', 'evaluation',
            'intermediate']:
    os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)

# 全局变量保存训练好的模型
svm_model = None
scaler = None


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


# 频域低通滤波器
def ideal_lowpass(shape, cutoff=40):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    X, Y = np.ogrid[:rows, :cols]
    mask = (np.sqrt((X - crow) ** 2 + (Y - ccol) ** 2) <= cutoff).astype(np.float32)
    return mask

def gaussian_lowpass(shape, cutoff=40):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    X, Y = np.ogrid[:rows, :cols]
    D2 = (X - crow) ** 2 + (Y - ccol) ** 2
    mask = np.exp(-D2 / (2 * cutoff ** 2)).astype(np.float32)
    return mask

def apply_lowpass(gray, filter_type='ideal', cutoff=40):
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    if filter_type == 'ideal':
        mask = ideal_lowpass(gray.shape, cutoff)
    else:
        mask = gaussian_lowpass(gray.shape, cutoff)
    fshift_f = fshift * mask
    f_ishift = np.fft.ifftshift(fshift_f)
    img_back = np.abs(np.fft.ifft2(f_ishift))
    return np.clip(img_back, 0, 255).astype(np.uint8)


# 多特征提取
def extract_features(roi_gray, mask=None):
    """
    提取车位的多维度特征
    返回: dict with features
    """
    if roi_gray is None or roi_gray.size == 0:
        return None

    # CLAHE增强
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(roi_gray)

    # 高斯平滑
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    # 用多边形掩膜
    if mask is not None:
        work_img = cv2.bitwise_and(blurred, blurred, mask=mask)
    else:
        work_img = blurred

    # Canny边缘
    edges = cv2.Canny(work_img, 40, 120)
    if mask is not None:
        edges = cv2.bitwise_and(edges, edges, mask=mask)

    # 形态学：闭运算连接边缘
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_close)

    # 开运算去噪
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)

    # 面积过滤（去掉小噪声）
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    clean = np.zeros_like(opened)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 30:
            clean[labels == i] = 255

    # 计算有效区域
    if mask is not None:
        total_area = np.count_nonzero(mask)
    else:
        total_area = clean.size

    # 特征1：边缘密度
    edge_px = np.count_nonzero(clean)
    density = edge_px / total_area if total_area > 0 else 0

    # 特征2：高频能量占比
    f = np.fft.fft2(enhanced.astype(np.float32))
    fshift = np.fft.fftshift(f)
    rows, cols = enhanced.shape
    crow, ccol = rows // 2, cols // 2
    Y, X = np.ogrid[:rows, :cols]
    D = np.sqrt((X - ccol) ** 2 + (Y - crow) ** 2)
    cutoff_freq = min(crow, ccol) * 0.25
    high_mask = (D > cutoff_freq).astype(np.float32)
    if mask is not None:
        # 对掩膜区域计算高频能量
        total_energy = np.sum(np.abs(fshift) * (mask / 255.0)) + 1e-8
        high_energy = np.sum(np.abs(fshift) * high_mask * (mask / 255.0)) / total_energy
    else:
        total_energy = np.sum(np.abs(fshift)) + 1e-8
        high_energy = np.sum(np.abs(fshift) * high_mask) / total_energy

    # 特征3：局部标准差
    if mask is not None:
        masked_pixels = enhanced[mask > 0]
        local_std = np.std(masked_pixels) if len(masked_pixels) > 0 else 0
        local_mean = np.mean(masked_pixels) if len(masked_pixels) > 0 else 0
    else:
        local_std = np.std(enhanced)
        local_mean = np.mean(enhanced)

    # 特征4：边缘连通域数量
    num_valid_components = 0
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 30:
            num_valid_components += 1
    component_density = num_valid_components / (total_area / 1000) if total_area > 0 else 0

    return {
        'density': density,
        'high_energy': high_energy,
        'local_std': local_std,
        'local_mean': local_mean,
        'component_density': component_density,
        'edges': edges,
        'closed': closed,
        'opened': opened,
        'clean': clean,
        'enhanced': enhanced
    }


# 训练SVM分类器
def train_svm(image_list, train_ratio=0.5):
    """用部分图像训练SVM分类器"""
    print("训练SVM分类器...")

    X = []
    y = []
    train_imgs = image_list[:int(len(image_list) * train_ratio)]

    for img_name in train_imgs:
        img_path = os.path.join(IMG_DIR, img_name)
        label_path = os.path.join(LABEL_DIR, img_name.replace('.jpg', '.txt'))
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        spaces = parse_label(label_path)
        if not spaces:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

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

            feat = extract_features(roi, mask)
            if feat is None:
                continue

            # 特征向量：[density, high_energy, local_std, local_mean, component_density]
            feature_vec = [
                feat['density'],
                feat['high_energy'],
                feat['local_std'],
                feat['local_mean'],
                feat['component_density']
            ]
            X.append(feature_vec)
            y.append(1 if sp['occupied'] else 0)

    X = np.array(X)
    y = np.array(y)

    print(f"  训练样本: {len(X)} (占用: {np.sum(y)}, 空闲: {len(y)-np.sum(y)})")

    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 训练SVM
    model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
    model.fit(X_scaled, y)

    # 训练集准确率
    train_acc = model.score(X_scaled, y)
    print(f"  训练集准确率: {train_acc:.3f}\n")

    # 保存模型
    model_path = os.path.join(MODEL_DIR, 'svm_model.pkl')
    scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)

    print(f"模型已保存: {MODEL_DIR}/")
    return model, scaler

def load_model():
    model_path = os.path.join(MODEL_DIR, 'svm_model.pkl')
    scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')

    if not os.path.exists(model_path):
        return None, None

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)

    return model, scaler

# 单张图像完整处理
def process_single_image(img_name):
    """处理单张图像，使用SVM分类器"""
    global svm_model, scaler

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

    # 保存原图
    cv2.imwrite(os.path.join(OUT_DIR, 'original', img_name), img)

    # 1. 预处理对比
    equ = cv2.equalizeHist(gray)
    gauss = cv2.GaussianBlur(gray, (5, 5), 0)
    mean_blur = cv2.blur(gray, (5, 5))

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, im, t in zip(axes, [gray, equ, gauss, mean_blur],
                         ['Original Gray', 'Histogram EQ', 'Gaussian Blur', 'Mean Blur']):
        ax.imshow(im, cmap='gray'); ax.set_title(t, fontsize=10); ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, '1_preprocess.png'), dpi=150)
    plt.close()

    # 2. 频域滤波对比
    ideal_lp = apply_lowpass(gray, 'ideal', cutoff=40)
    gauss_lp = apply_lowpass(gray, 'gaussian', cutoff=40)
    f = np.fft.fft2(gray.astype(np.float32))
    mag = np.log(np.abs(np.fft.fftshift(f)) + 1)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    axes[0].imshow(mag, cmap='jet'); axes[0].set_title('Spectrum', fontsize=10)
    axes[1].imshow(gray, cmap='gray'); axes[1].set_title('Original', fontsize=10)
    axes[2].imshow(ideal_lp, cmap='gray'); axes[2].set_title('Ideal Lowpass', fontsize=10)
    axes[3].imshow(gauss_lp, cmap='gray'); axes[3].set_title('Gaussian Lowpass', fontsize=10)
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, '2_freq_compare.png'), dpi=150)
    plt.close()

    # 3. 边缘检测对比
    preprocessed = gauss
    edges_canny = cv2.Canny(preprocessed, 50, 150)
    sobelx = cv2.convertScaleAbs(cv2.Sobel(preprocessed, cv2.CV_16S, 1, 0, ksize=3))
    sobely = cv2.convertScaleAbs(cv2.Sobel(preprocessed, cv2.CV_16S, 0, 1, ksize=3))

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    axes[0].imshow(preprocessed, cmap='gray'); axes[0].set_title('Gaussian', fontsize=10)
    axes[1].imshow(edges_canny, cmap='gray'); axes[1].set_title('Canny', fontsize=10)
    axes[2].imshow(sobelx, cmap='gray'); axes[2].set_title('Sobel X', fontsize=10)
    axes[3].imshow(sobely, cmap='gray'); axes[3].set_title('Sobel Y', fontsize=10)
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, '3_edge_compare.png'), dpi=150)
    plt.close()

    # 4. 分割对比
    # 用第一个有效车位的ROI做分割展示
    if len(spaces) > 0:
        # 取第一个车位
        sp = spaces[0]
        px, py, pw, ph = sp['bbox']
        x1, y1 = max(0, px), max(0, py)
        x2, y2 = min(w, px + pw), min(h, py + ph)

        if x1 < x2 and y1 < y2:
            roi = gauss[y1:y2, x1:x2]  # 用车位ROI

            _, fixed_bin = cv2.threshold(roi, 127, 255, cv2.THRESH_BINARY)
            _, otsu_bin = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            axes[0].imshow(roi, cmap='gray')
            axes[0].set_title('车位ROI', fontsize=12)
            axes[1].imshow(fixed_bin, cmap='gray')
            axes[1].set_title('固定阈值(127)', fontsize=12)
            axes[2].imshow(otsu_bin, cmap='gray')
            axes[2].set_title('Otsu', fontsize=12)
            for ax in axes: ax.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(img_dir, '4_segment_compare.png'), dpi=150)
            plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].imshow(preprocessed, cmap='gray'); axes[0].set_title('Preprocessed', fontsize=10)
    axes[1].imshow(fixed_bin, cmap='gray'); axes[1].set_title('Fixed(127)', fontsize=10)
    axes[2].imshow(otsu_bin, cmap='gray'); axes[2].set_title('Otsu', fontsize=10)
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, '4_segment_compare.png'), dpi=150)
    plt.close()

    #5. 逐车位分析
    results = []
    X_pred = []

    for idx, sp in enumerate(spaces):
        px, py, pw, ph = sp['bbox']
        x1, y1 = max(0, px), max(0, py)
        x2, y2 = min(w, px + pw), min(h, py + ph)

        if x1 >= x2 or y1 >= y2:
            continue

        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        # 多边形掩膜
        mask = np.zeros(roi.shape, dtype=np.uint8)
        local_poly = sp['polygon'] - [x1, y1]
        cv2.fillPoly(mask, [local_poly], 255)

        feat = extract_features(roi, mask)
        if feat is None:
            continue

        feature_vec = [
            feat['density'],
            feat['high_energy'],
            feat['local_std'],
            feat['local_mean'],
            feat['component_density']
        ]
        X_pred.append(feature_vec)

        # 保存前3个车位的形态学过程
        if idx < 3:
            fig, axes = plt.subplots(1, 5, figsize=(20, 4))
            axes[0].imshow(roi, cmap='gray')
            axes[0].set_title(f'ROI {idx}\nOriginal', fontsize=9)
            axes[1].imshow(feat['edges'], cmap='gray')
            axes[1].set_title('Canny', fontsize=9)
            axes[2].imshow(feat['closed'], cmap='gray')
            axes[2].set_title('Closed', fontsize=9)
            axes[3].imshow(feat['opened'], cmap='gray')
            axes[3].set_title('Opened', fontsize=9)
            axes[4].imshow(feat['clean'], cmap='gray')
            axes[4].set_title(f'Filtered\nDens={feat["density"]:.3f}', fontsize=9)
            for ax in axes: ax.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(img_dir, f'5_morph_roi{idx}.png'), dpi=150)
            plt.close()

        results.append({
            'id': idx,
            'true': sp['occupied'],
            'features': feat,
            'bbox': (x1, y1, x2-x1, y2-y1)
        })

    if not results:
        return None

    # SVM预测
    if svm_model is not None and scaler is not None:
        X_pred = np.array(X_pred)
        X_pred_scaled = scaler.transform(X_pred)
        predictions = svm_model.predict(X_pred_scaled)
        scores = svm_model.predict_proba(X_pred_scaled)[:, 1]  # 占用概率

        for r, pred, score in zip(results, predictions, scores):
            r['pred'] = bool(pred)
            r['score'] = score
    else:
        # 降级方案：使用Otsu
        density_scores = [r['features']['density'] for r in results]
        scores_arr = np.array(density_scores, dtype=np.float32)
        if scores_arr.max() > scores_arr.min():
            scaled = ((scores_arr - scores_arr.min()) / (scores_arr.max() - scores_arr.min()) * 255).astype(np.uint8)
            ret, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            threshold = float(ret) / 255.0 * (scores_arr.max() - scores_arr.min()) + scores_arr.min()
        else:
            threshold = 0.1
        for r, d in zip(results, density_scores):
            r['pred'] = d > threshold
            r['score'] = d

    correct = sum(1 for r in results if r['true'] == r['pred'])
    accuracy = correct / len(results) if results else 0

    # 最终结果图
    result_img = img.copy()
    for r in results:
        x, y, bw, bh = r['bbox']
        if r['pred']:
            color = (0, 0, 255)
            label = f"OCC({r['score']:.2f})"
        else:
            color = (0, 255, 0)
            label = f"FREE({r['score']:.2f})"
        cv2.rectangle(result_img, (x, y), (x+bw, y+bh), color, 2)
        cv2.putText(result_img, label, (x, max(y-5, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, color, 2)

    cv2.imwrite(os.path.join(OUT_DIR, 'final_result', img_name), result_img)

    # 得分图
    fig, ax = plt.subplots(figsize=(12, 5))
    ids = [r['id'] for r in results]
    score_vals = [r['score'] for r in results]
    colors = ['red' if r['true'] else 'green' for r in results]
    ax.bar(ids, score_vals, color=colors, edgecolor='black', alpha=0.8)
    if svm_model is not None:
        ax.axhline(0.5, color='blue', linestyle='--', linewidth=2, label='SVM Threshold=0.5')
    ax.set_xlabel('Space ID', fontsize=12)
    ax.set_ylabel('Occupancy Probability', fontsize=12)
    ax.set_title(f'Detection Results | Accuracy: {accuracy:.1%} ({correct}/{len(results)})', fontsize=14)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, '6_scores.png'), dpi=150)
    plt.close()

    return {
        'name': name,
        'accuracy': accuracy,
        'results': results
    }


# 批量处理
def batch_process(num_images=50, train_ratio=0.5):
    global svm_model, scaler

    all_imgs = [f for f in os.listdir(IMG_DIR) if f.endswith('.jpg')]
    random.seed(42)
    random.shuffle(all_imgs)
    test_imgs = all_imgs[:min(num_images, len(all_imgs))]

    print(f"模块A - 停车位占用检测（SVM分类器）")
    print(f"总图像: {len(test_imgs)} 张")
    print(f"训练集: {int(len(test_imgs) * train_ratio)} 张")
    print(f"测试集: {int(len(test_imgs) * (1 - train_ratio))} 张\n")

    # 训练SVM
    svm_model, scaler = train_svm(test_imgs, train_ratio)

    # 仅对测试集评估
    test_start = int(len(test_imgs) * train_ratio)
    test_set = test_imgs[test_start:]

    total_spaces = 0
    total_correct = 0
    all_failures = []

    for i, img_name in enumerate(test_set):
        result = process_single_image(img_name)
        if result:
            for r in result['results']:
                total_spaces += 1
                if r['true'] == r['pred']:
                    total_correct += 1
                else:
                    all_failures.append((img_name, r))

        if (i + 1) % 5 == 0 or i == len(test_set) - 1:
            current_acc = total_correct / total_spaces if total_spaces > 0 else 0
            print(f"  已测试 {i+1}/{len(test_set)}，当前准确率: {current_acc:.3f}")

    overall_acc = total_correct / total_spaces if total_spaces > 0 else 0

    # 保存报告
    with open(os.path.join(OUT_DIR, 'evaluation', 'report.txt'), 'w', encoding='utf-8') as f:
        f.write("模块A 停车位占用检测报告（SVM多特征分类器）\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"训练图像: {int(len(test_imgs) * train_ratio)} 张\n")
        f.write(f"测试图像: {len(test_set)} 张\n")
        f.write(f"测试车位总数: {total_spaces}\n")
        f.write(f"正确检测: {total_correct}\n")
        f.write(f"准确率: {overall_acc:.4f}\n\n")
        f.write("特征: 边缘密度、高频能量、局部标准差、灰度均值、连通域密度\n")
        f.write("分类器: SVM (RBF kernel, C=1.0)\n\n")
        f.write("技术路线:\n")
        f.write("1、预处理: 灰度化、高斯滤波、均值滤波、直方图均衡化\n")
        f.write("2、边缘检测: Canny、Sobel\n")
        f.write("3、分割: 固定阈值、Otsu阈值\n")
        f.write("4、形态学: 闭运算、开运算、面积过滤\n")
        f.write("5、频域: 理想低通、高斯低通\n")
        f.write("6、决策: SVM多特征分类\n\n")
        f.write(f"失败案例 ({len(all_failures)} 个):\n")
        for img_name, r in all_failures[:30]:
            f.write(f"  {img_name} Space#{r['id']}: true={r['true']} pred={r['pred']} score={r['score']:.4f}\n")

    print(f"\n{'='*60}")
    print(f"测试集准确率: {overall_acc:.3f}")
    print(f"失败案例: {len(all_failures)} 个")
    print(f"结果保存至: {OUT_DIR}/")
    print(f"{'='*60}")

    return overall_acc


if __name__ == '__main__':
    batch_process(300, train_ratio=0.7)