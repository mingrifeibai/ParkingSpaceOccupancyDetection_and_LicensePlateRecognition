import gradio as gr
import cv2
import numpy as np
import os
import pickle
import io
from PIL import Image, ImageDraw, ImageFont

# 导入模块
from module_a import (
    load_model as load_svm,
    extract_features,
    apply_lowpass,
    parse_label
)
from module_a import svm_model, scaler

from module_b import (
    CTCPlateRecognizer, CHARSET,
    get_plate_region, enhance_plate,
    apply_highpass_demo
)

# 配置路径
MODEL_DIR = 'models'
MODEL_B_PATH = 'models/crnn_plate_best.pth'

# 加载模型
# 模块A：SVM
loaded_model, loaded_scaler = load_svm()
if loaded_model is not None:
    svm_model = loaded_model
    scaler = loaded_scaler
    print("模块A (SVM) 加载成功")
else:
    print("模块A (SVM) 未训练，请先运行 module_a.py")

# 模块B：CRNN
recognizer = CTCPlateRecognizer(MODEL_B_PATH, CHARSET)
print("模块B (CRNN) 加载成功")

# 中文标注
def draw_chinese(img, text, pos, color=(0,255,0), size=24):
    """在OpenCV图片上写中文"""
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/simhei.ttf", size)
    except:
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)
        except:
            font = ImageFont.load_default()
    draw.text(pos, text, fill=color[::-1], font=font)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# 模块A：停车位占用检测
def parking_detection(image, label_file):
    if svm_model is None or scaler is None:
        return image, "❌ SVM模型未训练", None, None, None, None, None
    if image is None:
        return None, "请上传图片", None, None, None, None, None

    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 预处理、边缘、分割、形态学、频域
    equ = cv2.equalizeHist(gray)
    gauss = cv2.GaussianBlur(equ, (5,5), 0)
    canny = cv2.Canny(gauss, 50, 150)
    sobelx = cv2.convertScaleAbs(cv2.Sobel(gauss, cv2.CV_16S, 1, 0, ksize=3))
    edge_img = np.hstack([canny, sobelx])
    _, otsu = cv2.threshold(gauss, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    closed = cv2.morphologyEx(canny, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)))
    morph_img = np.hstack([closed, opened])
    ideal_lp = apply_lowpass(gray, 'ideal', 40)
    gauss_lp = apply_lowpass(gray, 'gaussian', 40)
    freq_img = np.hstack([ideal_lp, gauss_lp])

    #解析车位坐标
    spaces = []
    if label_file is not None:
        # gr.File 返回的是文件路径字符串，直接传给 parse_label
        label_path = label_file if isinstance(label_file, str) else label_file.name
        spaces = parse_label(label_path)
    else:
        # 降级：均分6个水平车位
        num_spots = 6
        spot_w = w // num_spots
        for i in range(num_spots):
            x1 = i * spot_w
            x2 = (i+1)*spot_w if i < num_spots-1 else w
            pts = np.array([[x1, 0], [x2, 0], [x2, h], [x1, h]], dtype=np.int32)
            spaces.append({
                'occupied': False,
                'polygon': pts,
                'bbox': (x1, 0, x2-x1, h)
            })

    #特征提取与SVM预测
    result_img = image.copy()
    report = ["=== 停车位占用检测报告 ===", ""]

    for idx, sp in enumerate(spaces):
        x, y, bw, bh = sp['bbox']
        roi = gray[y:y+bh, x:x+bw]
        if roi.size == 0:
            continue

        # 掩膜（有标签用多边形，否则全矩形）
        mask = np.zeros(roi.shape, dtype=np.uint8)
        if label_file is not None and sp['polygon'] is not None:
            local_poly = sp['polygon'] - [x, y]
            cv2.fillPoly(mask, [local_poly], 255)
        else:
            mask[:, :] = 255

        feat = extract_features(roi, mask)
        if feat is None:
            continue

        vec = [[feat['density'], feat['high_energy'], feat['local_std'],
                feat['local_mean'], feat['component_density']]]
        vec_scaled = scaler.transform(vec)
        pred = svm_model.predict(vec_scaled)[0]
        prob = svm_model.predict_proba(vec_scaled)[0][1]

        color = (0,0,255) if pred == 1 else (0,255,0)
        status = "占用" if pred == 1 else "空闲"
        cv2.rectangle(result_img, (x,y), (x+bw,y+bh), color, 2)
        result_img = draw_chinese(result_img, f"#{idx+1} {status}", (x+5, y+10), color, 20)
        report.append(f"车位{idx+1}: {status} (概率: {prob:.2f})")

    return result_img, "\n".join(report), gauss, edge_img, otsu, morph_img, freq_img

# 模块B：车牌增强与识别
def plate_recognition(image):
    if image is None:
        return None, "请上传图片", None, None, None, None

    temp_path = "temp_upload.jpg"
    cv2.imwrite(temp_path, image)

    plate_region, _, bbox = get_plate_region(temp_path)
    if plate_region is None:
        os.remove(temp_path)
        return image, "❌ 未检测到车牌（YOLO未找到车牌区域）", None, None, None, None

    full_img = image.copy()

    # 增强
    enhanced = enhance_plate(plate_region)
    if enhanced is None:
        os.remove(temp_path)
        return full_img, "❌ 增强失败", None, None, None, None

    # 识别
    plate_text, confidence = recognizer.recognize(enhanced['upscaled'])

    # 频域对比图
    gray_p = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    clahe_img = clahe.apply(gray_p)
    ideal_hp = apply_highpass_demo(clahe_img, 'ideal', 30)
    butter_hp = apply_highpass_demo(clahe_img, 'butterworth', 30)
    gauss_hp = apply_highpass_demo(clahe_img, 'gaussian', 30)
    freq_img = np.hstack([clahe_img, ideal_hp, butter_hp, gauss_hp])

    # 结果图
    x, y, w, h = bbox
    cv2.rectangle(full_img, (x,y), (x+w,y+h), (0,255,0), 3)
    label = f"{plate_text} ({confidence:.2f})"
    full_img = draw_chinese(full_img, label, (x, y-30), (0,255,0), 24)

    report = f"车牌号码: {plate_text}\n置信度: {confidence:.2%}"
    os.remove(temp_path)

    return full_img, report, enhanced['gray'], enhanced['clahe'], enhanced['sharpened'], freq_img

# Gradio 界面
with gr.Blocks(title="停车位检测与车牌识别系统") as app:
    gr.Markdown("# 🚗 停车位检测与车牌增强识别系统")
    gr.Markdown("---")

    with gr.Tabs():
        #模块A
        with gr.TabItem("🅿️ 模块A - 停车位占用检测"):
            gr.Markdown("上传停车场图片及对应的车位标签文件（.txt）。若不上传标签，将自动水平均分为6个车位。")
            with gr.Row():
                with gr.Column(scale=1, min_width=300):
                    input_a_img = gr.Image(label="📷 停车场图片", type="numpy", height=280)
                    input_a_label = gr.File(label="📄 车位标签文件 (.txt)", file_types=[".txt"])
                    btn_a = gr.Button("🔍 开始检测", variant="primary", size="lg")
                with gr.Column(scale=1, min_width=300):
                    output_a_img = gr.Image(label="✅ 检测结果", height=280)
                    output_a_report = gr.Textbox(label="📋 检测报告", lines=8, max_lines=12)
            gr.Markdown("### 📊 中间处理步骤")
            with gr.Row(equal_height=True):
                output_a_pre = gr.Image(label="预处理 (高斯滤波)", height=200)
                output_a_edge = gr.Image(label="边缘检测 (Canny+Sobel)", height=200)
                output_a_seg = gr.Image(label="分割 (Otsu)", height=200)
                output_a_morph = gr.Image(label="形态学 (闭运算+开运算)", height=200)
            with gr.Row():
                output_a_freq = gr.Image(label="频域滤波 (理想低通 + 高斯低通)", height=200)

        # 模块B
        with gr.TabItem("🔍 模块B - 车牌增强与识别"):
            gr.Markdown("上传 CCPD 风格的车牌图像，系统将自动定位、增强并识别车牌号码。")
            with gr.Row():
                with gr.Column(scale=1, min_width=300):
                    input_b = gr.Image(label="📷 待识别图片", type="numpy", height=280)
                    btn_b = gr.Button("🔍 开始识别", variant="primary", size="lg")
                with gr.Column(scale=1, min_width=300):
                    output_b_img = gr.Image(label="✅ 识别结果", height=280)
                    output_b_report = gr.Textbox(label="📋 识别报告", lines=4, max_lines=6)
            gr.Markdown("### ✨ 车牌增强过程")
            with gr.Row(equal_height=True):
                output_b_gray = gr.Image(label="灰度图", height=200)
                output_b_clahe = gr.Image(label="CLAHE 增强", height=200)
                output_b_sharpen = gr.Image(label="USM 锐化", height=200)
            with gr.Row():
                output_b_freq = gr.Image(label="频域高通滤波对比 (CLAHE → 理想/巴特沃斯/高斯)", height=200)

    # 事件绑定
    btn_a.click(
        fn=parking_detection,
        inputs=[input_a_img, input_a_label],
        outputs=[output_a_img, output_a_report,
                 output_a_pre, output_a_edge,
                 output_a_seg, output_a_morph, output_a_freq]
    )
    btn_b.click(
        fn=plate_recognition,
        inputs=input_b,
        outputs=[output_b_img, output_b_report,
                 output_b_gray, output_b_clahe,
                 output_b_sharpen, output_b_freq]
    )

# 启动
if __name__ == "__main__":
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft()
    )