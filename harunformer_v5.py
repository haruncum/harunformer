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

# ===== Mini Transformer Katmanları =====
class MiniTransformer:
    def __init__(self, embed_dim=8, vocab_size=4, lr=0.01):
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        self.lr = lr

        # Ağırlıklar
        self.Wq = np.random.randn(embed_dim, embed_dim) * 0.1
        self.Wk = np.random.randn(embed_dim, embed_dim) * 0.1
        self.Wv = np.random.randn(embed_dim, embed_dim) * 0.1
        self.W1 = np.random.randn(embed_dim, embed_dim*2) * 0.1
        self.W2 = np.random.randn(embed_dim*2, embed_dim) * 0.1
        self.embed = np.random.randn(vocab_size, embed_dim) * 0.1
        self.output = np.random.randn(embed_dim, vocab_size) * 0.1

    def self_attention(self, x):
        Q, K, V = x @ self.Wq, x @ self.Wk, x @ self.Wv
        scores = (Q @ K.T) / np.sqrt(self.embed_dim)
        weights = softmax(scores)
        return weights @ V

    def forward(self, inputs):
        x = self.embed[inputs]
        attn_out = self.self_attention(x)
        x = layer_norm(x + attn_out)
        ff_out = relu(x @ self.W1) @ self.W2
        x = layer_norm(x + ff_out)
        logits = x @ self.output
        probs = softmax(logits)
        return probs, x

    def train(self, data, targets, epochs=200):
        for epoch in range(epochs):
            total_loss = 0
            for inp, tgt in zip(data, targets):
                probs, _ = self.forward(inp)
                y_true = np.zeros_like(probs)
                y_true[np.arange(len(tgt)), tgt] = 1

                loss = -np.sum(y_true * np.log(probs + 1e-9)) / len(tgt)
                total_loss += loss

                grad_output = probs - y_true
                self.output -= self.lr * grad_output.mean(axis=0).reshape(-1, self.vocab_size)


            if epoch % 20 == 0:
                print(f"Epoch {epoch} | Loss: {total_loss:.4f}")

        print("\nEğitim tamamlandı ✅")

# ===== Deneme =====
# 0: kötü, 1: iyi, 2: harika, 3: berbat
vocab = {"kotu":0, "iyi":1, "harika":2, "berbat":3}
data = np.array([[0,1,2],[3,0,1],[1,2,0]])
targets = np.array([[1,2,2],[0,1,1],[2,2,1]])

model = MiniTransformer(embed_dim=8, vocab_size=len(vocab), lr=0.01)
model.train(data, targets)
