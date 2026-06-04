"""
模块B：车牌区域增强与识别（CCPD数据集）
"""

import os, random, cv2, numpy as np, torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

# 配置
CCPD_DIR = 'data/ccpd'
OUT_DIR = 'output/module_b'
MODEL_PATH = 'models/crnn_plate_best.pth'

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 加载 YOLO 检测模型
YOLO_MODEL_PATH = 'models/best.pt'
yolo_model = YOLO(YOLO_MODEL_PATH)

# CHARSET 定义
with open(r"charset.txt", 'r', encoding='utf-8') as f:
    chars = f.read().splitlines()
# 去掉最后的空格占位符
if chars and chars[-1] == ' ':
    chars = chars[:-1]
# 空白符放第一个
CHARSET = ['-'] + chars
print(f"从 plate_dict.txt 生成 CHARSET，长度: {len(CHARSET)}")

# 模型结构
class PlateCRNN(nn.Module):
    def __init__(self, num_classes=66):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d((2,2)),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d((2,2)),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d((2,1), stride=(2,1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d((2,1), stride=(2,1)),
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))
        self.rnn = nn.GRU(512, 256, bidirectional=True, num_layers=2, batch_first=False)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        cnn_feat = self.cnn(x)
        cnn_feat = self.adaptive_pool(cnn_feat)
        cnn_feat = cnn_feat.squeeze(2)
        cnn_feat = cnn_feat.permute(2, 0, 1)
        rnn_out, _ = self.rnn(cnn_feat)
        return self.fc(rnn_out)

# 车牌识别器
class CTCPlateRecognizer:
    def __init__(self, model_path, charset):
        self.charset = charset
        self.num_classes = len(charset)
        self.model = None
        self.load_model(model_path)

    def load_model(self, model_path):
        try:
            if not os.path.exists(model_path):
                print(f"  模型文件不存在: {model_path}")
                return

            state_dict = torch.load(model_path, map_location='cpu')
            self.model = PlateCRNN(num_classes=self.num_classes)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            print(f"  模型加载成功: {model_path}")
            print(f"  字符集大小: {self.num_classes}")
        except Exception as e:
            print(f"  模型加载失败: {e}")
            import traceback
            traceback.print_exc()

    def preprocess(self, plate_img):
        # 强制缩放到 48×160
        resized = cv2.resize(plate_img, (160, 48))

        # 归一化到 [-1, 1]
        normalized = (resized.astype(np.float32) / 127.5) - 1.0
        tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)
        return tensor

    def ctc_decode(self, output):
        _, max_indices = output.max(dim=1)
        result = []
        prev = -1
        for idx in max_indices.tolist():
            if idx != 0 and idx != prev:
                if idx < len(self.charset):
                    result.append(self.charset[idx])
            prev = idx
        return ''.join(result) if result else '?'

    def recognize(self, plate_img):
        if self.model is None:
            return "无模型", 0.0
        try:
            input_tensor = self.preprocess(plate_img)
            with torch.no_grad():
                output = self.model(input_tensor)
            if output.dim() == 3:
                output = output.squeeze(1)
            plate_text = self.ctc_decode(output)
            probs = torch.softmax(output, dim=1)
            max_probs, _ = probs.max(dim=1)
            confidence = max_probs.mean().item()
            return plate_text, confidence
        except Exception as e:
            return f"错误", 0.0

# 车牌提取 + 增强 + 频域展示
def order_points(pts):
    """四点排序：左上、右上、右下、左下"""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # 左上
    rect[2] = pts[np.argmax(s)]  # 右下
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # 右上
    rect[3] = pts[np.argmax(diff)]  # 左下
    return rect


def four_point_transform(image, pts):
    """透视变换，将四边形车牌区域拉正"""
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # 计算目标宽度（上下边取最大值）
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))

    # 计算目标高度（左右边取最大值）
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))

    # 目标四点（正面视角）
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype=np.float32)

    # 计算透视变换矩阵并应用
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped


def get_plate_region(img_path):
    """
    从图片中检测车牌区域。
    优先使用 YOLO 检测，失败时退回 CCPD 文件名解析。
    返回: (plate_img, pts, bbox) 或 (None, None, None)
    """
    img = cv2.imread(img_path)
    if img is None:
        return None, None, None

    # 1. 尝试 YOLO 检测
    results = yolo_model(img)
    if len(results[0].boxes) > 0:
        best = max(results[0].boxes, key=lambda x: x.conf)
        x1, y1, x2, y2 = map(int, best.xyxy[0])
        h, w = img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None, None, None
        plate = img[y1:y2, x1:x2]
        return plate, None, (x1, y1, x2 - x1, y2 - y1)

    # 2. 退回 CCPD 文件名解析
    try:
        name = os.path.basename(img_path).replace('.jpg', '')
        parts = name.split('-')
        if len(parts) < 7:
            return None, None, None
        vertices_str = parts[3]
        verts = vertices_str.split('_')
        pts = np.array([[int(v.split('&')[0]), int(v.split('&')[1])] for v in verts], dtype=np.float32)
        warped = four_point_transform(img, pts)
        x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
        return warped, pts, (x, y, w, h)
    except:
        return None, None, None


def usm_sharpen(gray, sigma=1.0, amount=0.8):
    blurred = cv2.GaussianBlur(gray, (0,0), sigma)
    return np.clip(cv2.addWeighted(gray.astype(np.float32), 1.0+amount,
                                    blurred.astype(np.float32), -amount, 0), 0, 255).astype(np.uint8)


def enhance_plate(plate_img):
    if plate_img is None or plate_img.size == 0: return None
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    clahe_result = clahe.apply(gray)
    denoised = cv2.bilateralFilter(clahe_result, d=9, sigmaColor=30, sigmaSpace=30)
    sharpened = usm_sharpen(denoised)
    clahe2 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6,6))
    final = clahe2.apply(sharpened)
    h, w = final.shape
    upscaled = cv2.resize(final, (w*2, h*2), interpolation=cv2.INTER_CUBIC)
    return {'gray':gray, 'clahe':clahe_result, 'denoised':denoised,
            'sharpened':sharpened, 'final':final, 'upscaled':upscaled}


def ideal_highpass(shape, cutoff=30):
    rows, cols = shape; crow, ccol = rows//2, cols//2
    Y, X = np.ogrid[:rows, :cols]
    return (np.sqrt((X-ccol)**2+(Y-crow)**2) > cutoff).astype(np.float32)

def butterworth_highpass(shape, cutoff=30, order=2):
    rows, cols = shape; crow, ccol = rows//2, cols//2
    Y, X = np.ogrid[:rows, :cols]
    D = np.sqrt((X-ccol)**2+(Y-crow)**2)
    return (1/(1+(cutoff/(D+1e-5))**(2*order))).astype(np.float32)

def gaussian_highpass(shape, cutoff=30):
    rows, cols = shape; crow, ccol = rows//2, cols//2
    Y, X = np.ogrid[:rows, :cols]
    D2 = (X-ccol)**2+(Y-crow)**2
    return (1-np.exp(-D2/(2*cutoff**2))).astype(np.float32)

def apply_highpass_demo(gray, filter_type='butterworth', cutoff=30):
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    if filter_type=='ideal': mask=ideal_highpass(gray.shape,cutoff)
    elif filter_type=='gaussian': mask=gaussian_highpass(gray.shape,cutoff)
    else: mask=butterworth_highpass(gray.shape,cutoff)
    mag, phase = np.abs(fshift), np.angle(fshift)
    mag_log = np.log1p(mag)
    mag_enhanced = np.expm1(mag_log*(0.5+1.0*mask))
    fshift_new = mag_enhanced*np.exp(1j*phase)
    f_ishift = np.fft.ifftshift(fshift_new)
    return cv2.normalize(np.abs(np.fft.ifft2(f_ishift)), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def generate_freq_comparison(img_paths):
    os.makedirs(os.path.join(OUT_DIR, 'freq_compare'), exist_ok=True)
    print("生成频域滤波对比图（3张）...")
    for idx, img_path in enumerate(img_paths[:3]):
        plate_region, _, _ = get_plate_region(img_path)
        if plate_region is None: continue
        gray = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        clahe_img = clahe.apply(gray)
        name = os.path.basename(img_path).replace('.jpg','')
        ideal_hp = apply_highpass_demo(clahe_img, 'ideal', 5)
        butter_hp = apply_highpass_demo(clahe_img, 'butterworth', 5)
        gauss_hp = apply_highpass_demo(clahe_img, 'gaussian', 5)
        mag = np.log(np.abs(np.fft.fftshift(np.fft.fft2(clahe_img.astype(np.float32))))+1)
        fig, axes = plt.subplots(1,5,figsize=(22,4))
        axes[0].imshow(mag, cmap='jet'); axes[0].set_title('Spectrum')
        axes[1].imshow(clahe_img, cmap='gray'); axes[1].set_title('Input')
        axes[2].imshow(ideal_hp, cmap='gray'); axes[2].set_title('Ideal HP')
        axes[3].imshow(butter_hp, cmap='gray'); axes[3].set_title('Butterworth HP')
        axes[4].imshow(gauss_hp, cmap='gray'); axes[4].set_title('Gaussian HP')
        for ax in axes: ax.axis('off')
        plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR,'freq_compare',f'{name}_freq.png'),dpi=200); plt.close()
    with open(os.path.join(OUT_DIR,'freq_compare','analysis.txt'),'w',encoding='utf-8') as f:
        f.write("频域高通滤波不用于实际增强的原因：\n1.振铃效应\n2.噪声放大\n3.小尺寸不稳定\n4.参数敏感\n")
    print("频域对比完成\n")


def process_single_image(img_path, recognizer):
    plate_region, pts, bbox = get_plate_region(img_path)
    if plate_region is None:
        return None, None

    full_img = cv2.imread(img_path)
    if full_img is None:
        return None, None

    name = os.path.basename(img_path).replace('.jpg', '')
    x, y, w, h = bbox

    # 1. 保存裁剪后的矩形车牌
    crop = full_img[y:y+h, x:x+w].copy()
    os.makedirs(os.path.join(OUT_DIR, 'original'), exist_ok=True)
    cv2.imwrite(os.path.join(OUT_DIR, 'original', f'{name}_crop.jpg'), crop)

    # 2. 保存透视矫正后的车牌
    if pts is not None:
        warped = four_point_transform(full_img, pts)
        cv2.imwrite(os.path.join(OUT_DIR, 'original', f'{name}_warped.jpg'), warped)
    else:
        # 如果没有角点，可以复制裁剪图并标注未矫正，或直接跳过
        cv2.imwrite(os.path.join(OUT_DIR, 'original', f'{name}_warped.jpg'), crop)

    # 保存原始全图
    cv2.imwrite(os.path.join(OUT_DIR, 'original', f'{name}_full.jpg'), full_img)

    # 3. 空间域增强
    results = enhance_plate(plate_region)  # 注意：这里用 plate_region 作为增强输入（YOLO裁剪或矫正后）
    if results is None:
        return None, None

    # 4. 合并增强6步骤为一张图
    steps = [
        ('灰度化', results['gray']),
        ('CLAHE(1)', results['clahe']),
        ('双边滤波', results['denoised']),
        ('USM锐化', results['sharpened']),
        ('CLAHE(2)', results['final']),
        ('上采样x2', results['upscaled'])
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for ax, (title, img) in zip(axes, steps):
        ax.imshow(img, cmap='gray')
        ax.set_title(title, fontsize=12)
        ax.axis('off')
    plt.tight_layout()
    img_dir = os.path.join(OUT_DIR, 'spatial_enhance')
    os.makedirs(img_dir, exist_ok=True)
    plt.savefig(os.path.join(img_dir, f'{name}_enhance.png'), dpi=150)
    plt.close()

    # 5. CRNN识别
    plate_text, confidence = recognizer.recognize(results['upscaled'])

    # 6. 画框标注结果
    result_img = full_img.copy()
    cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 3)

    # PIL写中文标签
    result_pil = Image.fromarray(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(result_pil)
    label = f"{plate_text} ({confidence:.2f})"
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/simhei.ttf", 24)
    except:
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 24)
        except:
            font = ImageFont.load_default()
    bbox_text = draw.textbbox((0, 0), label, font=font)
    tw = bbox_text[2] - bbox_text[0]
    th = bbox_text[3] - bbox_text[1]
    draw.rectangle([(x, y - th - 10), (x + tw + 10, y)], fill=(0, 255, 0))
    draw.text((x + 5, y - th - 10), label, fill=(0, 0, 0), font=font)
    result_img = cv2.cvtColor(np.array(result_pil), cv2.COLOR_RGB2BGR)
    os.makedirs(os.path.join(OUT_DIR, 'recognition_result'), exist_ok=True)
    cv2.imwrite(os.path.join(OUT_DIR, 'recognition_result', f'{name}_result.jpg'), result_img)

    return results, plate_text

def batch_process(image_paths, recognizer):
    total = len(image_paths)
    success = 0
    recognition_results = []

    # 确保所有输出目录都存在
    for sub in ['original', 'freq_compare', 'spatial_enhance', 'recognition_result', 'evaluation']:
        os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)


    print(f"开始处理 {total} 张图像...\n")
    generate_freq_comparison(image_paths)
    for i, img_path in enumerate(image_paths):
        _, plate_text = process_single_image(img_path, recognizer)
        if _ is not None:
            success += 1
            recognition_results.append((os.path.basename(img_path), plate_text))
        if (i+1)%10==0 or i==total-1:
            print(f"  已处理 {i+1}/{total}，成功 {success}，最新: {plate_text}")
    with open(os.path.join(OUT_DIR,'evaluation','report.txt'),'w',encoding='utf-8') as f:
        f.write(f"模块B 车牌增强与识别报告\n测试: {total}，成功: {success}\n\n")
        for img_name, text in recognition_results:
            f.write(f"  {img_name}: {text}\n")
    print(f"\n完成: {success}/{total}")
    return success


if __name__ == '__main__':
    print("="*60)
    print("模块B - 车牌增强与识别")
    print("="*60+"\n")
    recognizer = CTCPlateRecognizer(MODEL_PATH, CHARSET)
    all_imgs = [os.path.join(CCPD_DIR,f) for f in os.listdir(CCPD_DIR) if f.endswith('.jpg')]
    random.seed(42); random.shuffle(all_imgs)
    test_imgs = all_imgs[:min(100, len(all_imgs))]
    print(f"选取 {len(test_imgs)} 张图像\n")
    batch_process(test_imgs, recognizer)
    print(f"\n结果保存至: {OUT_DIR}/")