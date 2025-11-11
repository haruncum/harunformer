import numpy as np

# ---------- Yardımcı fonksiyonlar ----------
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def relu(x):
    return np.maximum(0, x)
def layer_norm(x, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    std = np.std(x, axis=-1, keepdims=True)
    return (x - mean) / (std + eps)

# ---------- Self-Attention ----------
def self_attention(x):
    d = x.shape[-1]  # embed boyutu
    Wq, Wk, Wv = [np.random.randn(d, d) for _ in range(3)]
    
    Q, K, V = x @ Wq, x @ Wk, x @ Wv
    scores = (Q @ K.T) / np.sqrt(d)
    weights = softmax(scores)
    out = weights @ V
    return out

# ---------- Feed Forward ----------
def feed_forward(x):
    d = x.shape[-1]
    W1 = np.random.randn(d, d*2)
    W2 = np.random.randn(d*2, d)
    return relu(x @ W1) @ W2

# ---------- Transformer Bloğu ----------
def transformer_block(x):
    # 1) Self-Attention
    attn_out = self_attention(x)
    x = layer_norm(x + attn_out)  # normalizasyon eklendi

    # 2) Feed Forward
    ff_out = feed_forward(x)
    x = layer_norm(x + ff_out)  # yine normalizasyon

    return x


# ---------- Deneme ----------
# 5 kelimelik bir cümle (her kelime 8 boyutlu)
x = np.random.randn(5, 8)

print("Girdi:\n", x)
out = transformer_block(x)
print("\nÇıktı:\n", out)
