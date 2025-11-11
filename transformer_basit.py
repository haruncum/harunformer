import numpy as np

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum(axis=-1, keepdims=True)

# Girdi (3 kelime, her biri 4 boyutlu vektör)
x = np.random.rand(3, 4)

# Ağırlıklar
Wq = np.random.rand(4, 4)
Wk = np.random.rand(4, 4)
Wv = np.random.rand(4, 4)

# Q, K, V hesapla
Q = x @ Wq
K = x @ Wk
V = x @ Wv

# Attention skorları
scores = Q @ K.T / np.sqrt(4)
weights = softmax(scores)

# Çıktı
out = weights @ V

print("Self-attention çıktı:")
print(out)
