import struct
import numpy as np
import matplotlib.pyplot as plt

def load_image(filename):
    with open(filename, 'rb') as f:
        header = f.readline()
        if header != b'P5\n':
            raise ValueError('Not a PGM file')
        while True:
            line = f.readline()
            if line[0] != ord('#'):
                width, height = map(int, line.split())
                break
        maxval = int(f.readline())
        image_data = f.read()
    return np.array([[image_data[i * width + j] for j in range(width)] for i in range(height)], dtype=np.float32)

def sobel_filters():
    Gx = np.array([[1, 0, -1],
                   [2, 0, -2],
                   [1, 0, -1]], dtype=np.float32)
    
    Gy = np.array([[1, 2, 1],
                   [0, 0, 0],
                   [-1, -2, -1]], dtype=np.float32)
    
    return Gx, Gy

def convolve(image, kernel):
    kernel_height, kernel_width = kernel.shape
    pad_height = kernel_height // 2
    pad_width = kernel_width // 2
    padded_image = np.pad(image, ((pad_height, pad_height), (pad_width, pad_width)), mode='constant')
    output = np.zeros_like(image)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            output[i, j] = np.sum(padded_image[i:i + kernel_height, j:j + kernel_width] * kernel)
    return output

def harris_corners(image, k=0.05):
    Gx, Gy = sobel_filters()
    Ix = convolve(image, Gx)
    Iy = convolve(image, Gy)

    Ixx = Ix ** 2
    Iyy = Iy ** 2
    Ixy = Ix * Iy

    # Gaussian filter
    gauss_kernel = np.ones((5, 5), dtype=np.float32) / 25
    Sxx = convolve(Ixx, gauss_kernel)
    Syy = convolve(Iyy, gauss_kernel)
    Sxy = convolve(Ixy, gauss_kernel)

    # Harris response
    det_M = (Sxx * Syy) - (Sxy ** 2)
    trace_M = Sxx + Syy
    R = det_M - k * (trace_M ** 2)

    return R

def detect_corners(R, threshold):
    corners = np.argwhere(R > threshold)
    return corners

image_path = "Kohn_-image-1024x697.pgm"
image = load_image(image_path)

harris_response = harris_corners(image, k=0.05)

threshold_value = np.max(harris_response) * 0.01
corners = detect_corners(harris_response, threshold_value)

# Plotting the original image and detected corners
plt.imshow(image, cmap='gray')
plt.scatter(corners[:, 1], corners[:, 0], color='red', s=1)
plt.title('Harris Corner Detection')
plt.axis('off')
plt.show()
