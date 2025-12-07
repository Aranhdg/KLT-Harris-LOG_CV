import numpy as np
import matplotlib.pyplot as plt

def generate_log_kernel(size, sigma):

    # Ensure size is odd
    size = max(3, size | 1)
    log_kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2

    for x in range(size):
        for y in range(size):
            x_dist = x - center
            y_dist = y - center
            norm = ((x_dist ** 2 + y_dist ** 2 - 2 * sigma ** 2) / sigma ** 4)
            gaussian = np.exp(-(x_dist ** 2 + y_dist ** 2) / (2 * sigma ** 2))
            log_kernel[x, y] = norm * gaussian

    log_kernel -= log_kernel.mean()  # Normalize kernel values
    return log_kernel

def apply_convolution(image, kernel):
    """Apply convolution using a kernel to the image."""
    img_height, img_width = image.shape
    kernel_size = kernel.shape[0]
    pad_width = kernel_size // 2
    padded_image = np.pad(image, pad_width, mode='constant', constant_values=0)
    result = np.zeros_like(image, dtype=np.float32)

    for i in range(img_height):
        for j in range(img_width):

            region = padded_image[i:i + kernel_size, j:j + kernel_size]
 
            result[i, j] = np.sum(region * kernel)

    return result

image = np.array([
    [255, 255, 255, 255, 0],
    [255, 255, 255, 255, 0],
    [255, 255, 255, 255, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0]
], dtype=np.float32)

log_kernel = generate_log_kernel(5, 1.4)

log_result = apply_convolution(image, log_kernel)

plt.imshow(log_result, cmap='gray')
plt.title('Laplacian of Gaussian Result')
plt.axis('off')
plt.show()
