import numpy as np

# ===== Yardımcı Fonksiyonlar =====
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def relu(x):
    return np.maximum(0, x)

def layer_norm(x, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    std = np.std(x, axis=-1, keepdims=True)
    return (x - mean) / (std + eps)

# ===== Transformer Katmanları =====
def self_attention(x, Wq, Wk, Wv):
    d = x.shape[-1]
    Q, K, V = x @ Wq, x @ Wk, x @ Wv
    scores = (Q @ K.T) / np.sqrt(d)
    weights = softmax(scores)
    return weights @ V

def feed_forward(x, W1, W2):
    return relu(x @ W1) @ W2

def transformer_block(x, params):
    Wq, Wk, Wv, W1, W2 = params
    attn_out = self_attention(x, Wq, Wk, Wv)
    x = layer_norm(x + attn_out)
    ff_out = feed_forward(x, W1, W2)
    x = layer_norm(x + ff_out)
    return x

# ===== Eğitim Fonksiyonları =====
def loss_fn(pred, target):
    return np.mean((pred - target) ** 2)

def update_params(params, grads, lr):
    return [p - lr * g for p, g in zip(params, grads)]

# ===== Başlangıç =====
np.random.seed(42)
embed_dim = 8
seq_len = 4

# Ağırlıklar
params = [np.random.randn(embed_dim, embed_dim) * 0.1 for _ in range(5)]

# Örnek veri (girdi & hedef)
x = np.random.randn(seq_len, embed_dim)
target = np.random.randn(seq_len, embed_dim)

lr = 0.01
epochs = 50

for epoch in range(epochs):
    out = transformer_block(x, params)
    loss = loss_fn(out, target)
    
    # 🔹 Basit "fake gradient" mantığıyla güncelleme (gerçek gradient yok)
    grads = [np.sign(np.random.randn(*p.shape)) * 0.01 for p in params]
    params = update_params(params, grads, lr)
    
    if epoch % 10 == 0:
        print(f"Epoch {epoch} | Loss: {loss:.4f}")

print("\nEğitim tamamlandı ✅")
print("Son loss:", loss_fn(transformer_block(x, params), target))
