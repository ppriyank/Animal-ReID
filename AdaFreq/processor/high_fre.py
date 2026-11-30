import numpy as np
import cv2
import torch
import os
import torchvision.transforms as transforms
import torch.nn as nn
import random
def gaussian_high_pass_filter(fshift, D):
    h, w = fshift.shape
    y, x = np.ogrid[:h, :w]
    center = (h / 2, w / 2)
    distance = np.sqrt((x - center[1])**2 + (y - center[0])**2)
    gaussian = 1 - np.exp(-(distance**2) / (2 * (D**2)))
    return fshift * gaussian

def ifft(fshift):
    ishift = np.fft.ifftshift(fshift)
    iimg = np.fft.ifft2(ishift)
    iimg = np.abs(iimg)
    return iimg

def extract_high_freq_component(img, D):
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    high_freq_fshift = gaussian_high_pass_filter(fshift, D)

    high_freq_img = ifft(high_freq_fshift)

    high_freq_img = cv2.normalize(high_freq_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return high_freq_img



def gaussian_filter_high_f(fshift, D):
    h, w = fshift.shape
    x, y = np.mgrid[0:h, 0:w]
    center = (int((h - 1) / 2), int((w - 1) / 2))

    dis_square = (x - center[0]) ** 2 + (y - center[1]) ** 2

    template = np.exp(- dis_square / (2 * D ** 2))

    return template * fshift


def gaussian_filter_low_f(fshift, D):

    h, w = fshift.shape            # high_freq_part_img = high_freq_part_img.permute()

    x, y = np.mgrid[0:h, 0:w]
    center = (int((h - 1) / 2), int((w - 1) / 2))

    dis_square = (x - center[0]) ** 2 + (y - center[1]) ** 2

    template = 1 - np.exp(- dis_square / (2 * D ** 2))  # 高斯过滤器

    return template * fshift

def bbox(shape, lam):
    # Paper Eq. 2 (FMA): M_alpha is a random box covering a fraction `lam` (alpha in [0, 0.5])
    # of the spectrum; that region is taken from the original spectrum, the rest stays high-frequency.
    H, W = shape[:2]

    cut_ratio = np.sqrt(lam)
    cut_w = int(W * cut_ratio)
    cut_h = int(H * cut_ratio)

    cx = np.random.randint(0, W)
    cy = np.random.randint(0, H)

    # clip the top-left corner so the box always stays fully inside (area is preserved)
    x1 = np.clip(cx - cut_w // 2, 0, W - cut_w)
    y1 = np.clip(cy - cut_h // 2, 0, H - cut_h)

    x2 = x1 + cut_w
    y2 = y1 + cut_h

    return x1, y1, x2, y2



def fft_image(image):
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    return fshift
def ifft(fshift):

    ishift = np.fft.ifftshift(fshift)
    iimg = np.fft.ifftn(ishift)
    iimg = np.abs(iimg)
    return iimg


class HighFrequencyFilter:
    def __init__(self):
        super().__init__()

    def get_low_high_f(self, img, radius_ratio, D):

        f = np.fft.fftn(img)  # Compute the N-dimensional discrete Fourier Transform.
        fshift = np.fft.fftshift(f)


        hight_parts_fshift = gaussian_filter_low_f(fshift.copy(), D=D)
        low_parts_fshift = gaussian_filter_high_f(fshift.copy(), D=D)

        low_parts_img = ifft(low_parts_fshift)
        high_parts_img = ifft(hight_parts_fshift)

        img_new_low = (low_parts_img - np.amin(low_parts_img)) / (
                    np.amax(low_parts_img) - np.amin(low_parts_img) + 0.00001)
        img_new_high = (high_parts_img - np.amin(high_parts_img) + 0.00001) / (
                np.amax(high_parts_img) - np.amin(high_parts_img) + 0.00001)

        # uint8
        img_new_low = np.array(img_new_low * 255, np.uint8)
        img_new_high = np.array(img_new_high * 255, np.uint8)
        return img_new_low, img_new_high



    def apply_filter(self, images, y=1):
        """Frequency-Domain Mixed Augmentation, exactly paper Eq. 1-3 (no intermediate abs / rescaling):
            F    = FFT(I)                                  (Eq. 1, single-channel I)
            F_h  = Gaussian-high-pass(F)
            F'_h = (1 - M_alpha) * F_h + M_alpha * F      (Eq. 2, square M_alpha covering alpha in [0, 0.5])
            I_h  = IFFT(F'_h)                              (Eq. 3)
        `images` are the already-normalized training tensors, so I_h stays in the same value space as the
        original-branch input (no per-image min-max normalization). y=0 gives the low-pass variant."""
        high_freq_results = []
        D = 70  # Gaussian cutoff (not specified in the paper; authors' code value)
        for image in images:
            img = image.permute(1, 2, 0).numpy().astype(np.float32)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)                 # single-channel I

            F_full = np.fft.fftshift(np.fft.fft2(gray))                    # Eq. 1 (centred spectrum)
            if y == 0:
                F_h = gaussian_filter_high_f(F_full.copy(), D=D)           # exp(-d^2/2D^2): low-pass template
            else:
                F_h = gaussian_filter_low_f(F_full.copy(), D=D)            # 1 - exp(-d^2/2D^2): high-pass template

            lam = np.random.beta(1.0, 1.0) * 0.5                            # alpha ~ U[0, 0.5]
            bbx1, bby1, bbx2, bby2 = bbox(F_h.shape, lam)
            F_mix = F_h                                                     # Eq. 2: inside M_alpha take F,
            F_mix[bbx1:bbx2, bby1:bby2] = F_full[bbx1:bbx2, bby1:bby2]      #        outside keep F_h

            # Eq. 3. The box breaks Hermitian symmetry, so the IFFT is complex in general;
            # the real part is the (only) real-valued image consistent with Eq. 3.
            I_h = np.fft.ifft2(np.fft.ifftshift(F_mix)).real.astype(np.float32)

            high_freq_results.append(torch.from_numpy(I_h).unsqueeze(0).repeat(3, 1, 1))  # 3 ch for the ViT

        return high_freq_results
