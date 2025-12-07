import struct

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
    return [[image_data[i * width + j] for j in range(width)] for i in range(height)], width, height

def mean(data):
    n = len(data)
    m = len(data[0])
    return [sum(data[i][j] for i in range(n)) / n for j in range(m)]

def covariance_matrix(data, mean_values):
    n = len(data)
    m = len(data[0])
    cov_matrix = [[0] * m for _ in range(m)]
    
    for i in range(n):
        for j in range(m):
            for k in range(m):
                cov_matrix[j][k] += (data[i][j] - mean_values[j]) * (data[i][k] - mean_values[k])
    
    for j in range(m):
        for k in range(m):
            cov_matrix[j][k] /= (n - 1)
    
    return cov_matrix

def eigenvalues_and_vectors(cov_matrix):
    n = len(cov_matrix)
    
    def power_iteration(A, num_simulations):
        b_k = [1] * n
        for _ in range(num_simulations):
            b_k1 = [sum(A[i][j] * b_k[j] for j in range(n)) for i in range(n)]
            b_k1_norm = sum(x**2 for x in b_k1)**0.5
            b_k = [x / b_k1_norm for x in b_k1]
        eigenvalue = sum(b_k1[j] * b_k[j] for j in range(n))
        return eigenvalue, b_k

    eigenvalues = []
    eigenvectors = []
    
    for _ in range(n):
        eigenvalue, eigenvector = power_iteration(cov_matrix, 100)
        eigenvalues.append(eigenvalue)
        eigenvectors.append(eigenvector)
        
        outer_product = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                outer_product[i][j] = eigenvector[i] * eigenvector[j]
        
        for i in range(n):
            for j in range(n):
                cov_matrix[i][j] -= outer_product[i][j] * eigenvalue
        
    return eigenvalues, eigenvectors

def sort_eigenpairs(eigenvalues, eigenvectors):
    eigenpairs = list(zip(eigenvalues, eigenvectors))
    eigenpairs.sort(key=lambda x: x[0], reverse=True)
    return zip(*eigenpairs)

def klt(image_data, n_components):
    mean_values = mean(image_data)
    centered_data = [[image_data[i][j] - mean_values[j] for j in range(len(image_data[0]))] for i in range(len(image_data))]
    cov_matrix = covariance_matrix(centered_data, mean_values)
    eigenvalues, eigenvectors = eigenvalues_and_vectors(cov_matrix)
    sorted_eigenvalues, sorted_eigenvectors = sort_eigenpairs(eigenvalues, eigenvectors)
    selected_vectors = [sorted_eigenvectors[i] for i in range(n_components)]
    projected_data = [[sum(centered_data[i][j] * selected_vectors[j][k] for j in range(len(centered_data[0]))) 
                        for k in range(n_components)] for i in range(len(centered_data))]
    return projected_data

image_path = "Kohn_-image-1024x697.pgm"
image_data, width, height = load_image(image_path)

flattened_image = [pixel for row in image_data for pixel in row]

projected_data = klt(image_data, n_components=2)

print("Projected Data:")
for row in projected_data[:5]:
    print(row)
