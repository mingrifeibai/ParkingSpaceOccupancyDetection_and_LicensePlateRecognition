# utils.py
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

plt.rcParams['axes.unicode_minus'] = False

def ideal_lowpass(shape, cutoff=50):
    rows, cols = shape
    crow, ccol = rows//2, cols//2
    X, Y = np.ogrid[:rows, :cols]
    mask = (np.sqrt((X-crow)**2 + (Y-ccol)**2) <= cutoff).astype(np.float32)
    return mask

def gaussian_lowpass(shape, cutoff=50):
    rows, cols = shape
    crow, ccol = rows//2, cols//2
    X, Y = np.ogrid[:rows, :cols]
    D = np.sqrt((X-crow)**2 + (Y-ccol)**2)
    mask = np.exp(-(D**2)/(2*cutoff**2))
    return mask

def ideal_highpass(shape, cutoff=30):
    rows, cols = shape
    crow, ccol = rows//2, cols//2
    X, Y = np.ogrid[:rows, :cols]
    mask = (np.sqrt((X-crow)**2 + (Y-ccol)**2) > cutoff).astype(np.float32)
    return mask

def butterworth_highpass(shape, cutoff=30, order=2):
    rows, cols = shape
    crow, ccol = rows//2, cols//2
    X, Y = np.ogrid[:rows, :cols]
    D = np.sqrt((X-crow)**2 + (Y-ccol)**2)
    mask = 1/(1 + (cutoff/(D+1e-5))**(2*order))
    return mask

def homomorphic_filter(gray, gamma_low=0.5, gamma_high=2.0, cutoff=30):
    gray = gray.astype(np.float32) + 1e-5
    ln_img = np.log(gray)
    f = np.fft.fft2(ln_img)
    fshift = np.fft.fftshift(f)
    rows, cols = gray.shape
    crow, ccol = rows//2, cols//2
    X, Y = np.ogrid[:rows, :cols]
    D = np.sqrt((X-crow)**2 + (Y-ccol)**2)
    H = (gamma_high - gamma_low) * (1 - np.exp(-(D**2)/(2*cutoff**2))) + gamma_low
    fshift_filtered = fshift * H
    f_ishift = np.fft.ifftshift(fshift_filtered)
    img_back = np.fft.ifft2(f_ishift)
    exp_img = np.exp(np.real(img_back))
    return cv2.normalize(exp_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

def apply_freq_filter(gray, filter_type="ideal_lowpass", cutoff=50):
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    if filter_type == "ideal_lowpass":
        mask = ideal_lowpass(gray.shape, cutoff)
    elif filter_type == "gaussian_lowpass":
        mask = gaussian_lowpass(gray.shape, cutoff)
    elif filter_type == "ideal_highpass":
        mask = ideal_highpass(gray.shape, cutoff)
    elif filter_type == "butterworth_highpass":
        mask = butterworth_highpass(gray.shape, cutoff)
    else:
        mask = np.ones_like(fshift)
    fshift_f = fshift * mask
    spectrum = np.log(1 + np.abs(fshift))
    spectrum_filtered = np.log(1 + np.abs(fshift_f))
    f_ishift = np.fft.ifftshift(fshift_f)
    img_back = np.abs(np.fft.ifft2(f_ishift))
    img_back = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img_back, spectrum, spectrum_filtered

def edge_detect(gray, method="canny"):
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    if method == "canny":
        return cv2.Canny(blurred, 50, 150)
    elif method == "sobel":
        return cv2.convertScaleAbs(cv2.Sobel(blurred, cv2.CV_16S, 1, 0, ksize=3))
    elif method == "prewitt":
        return cv2.convertScaleAbs(cv2.filter2D(blurred, cv2.CV_16S, np.array([[-1,0,1],[-1,0,1],[-1,0,1]])))
    return blurred

def morph_process(img, op="close", kernel_size=(3,3)):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    if op == "close":
        return cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    elif op == "open":
        return cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    return img

def save_compare(imgs, titles, save_path, figsize=(12,4)):
    fig, axes = plt.subplots(1, len(imgs), figsize=figsize)
    for ax, img, title in zip(axes, imgs, titles):
        if len(img.shape) == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()