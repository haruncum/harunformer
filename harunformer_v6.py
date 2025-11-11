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

# ===== Mini Transformer =====
class MiniSentimentTransformer:
    def __init__(self, embed_dim=8, vocab_size=4, num_classes=2, lr=0.05):
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.lr = lr

        # Ağırlıklar
        self.embed = np.random.randn(vocab_size, embed_dim) * 0.1
        self.Wq = np.random.randn(embed_dim, embed_dim) * 0.1
        self.Wk = np.random.randn(embed_dim, embed_dim) * 0.1
        self.Wv = np.random.randn(embed_dim, embed_dim) * 0.1
        self.W1 = np.random.randn(embed_dim, embed_dim*2) * 0.1
        self.W2 = np.random.randn(embed_dim*2, embed_dim) * 0.1
        self.output = np.random.randn(embed_dim, num_classes) * 0.1

    def self_attention(self, x):
        Q, K, V = x @ self.Wq, x @ self.Wk, x @ self.Wv
        scores = (Q @ K.T) / np.sqrt(self.embed_dim)
        weights = softmax(scores)
        return weights @ V

    def forward(self, inp):
        x = self.embed[inp]
        attn_out = self.self_attention(x)
        x = layer_norm(x + attn_out)
        ff_out = relu(x @ self.W1) @ self.W2
        x = layer_norm(x + ff_out)
        # Sadece son token'ı alıyoruz (cümle temsili)
        x = x.mean(axis=0)
        logits = x @ self.output
        probs = softmax(logits)
        return probs

    def train(self, data, labels, epochs=200):
        for epoch in range(epochs):
            total_loss = 0
            for inp, label in zip(data, labels):
                probs = self.forward(inp)
                y_true = np.zeros(self.num_classes)
                y_true[label] = 1

                loss = -np.sum(y_true * np.log(probs + 1e-9))
                total_loss += loss

                grad_output = probs - y_true
                grad = np.outer(self.embed[inp].mean(axis=0), grad_output)
                self.output -= self.lr * grad

                # Küçük bir embed güncellemesi de ekleyelim
                self.embed[inp] -= self.lr * np.mean(grad_output) * 0.05


            if epoch % 20 == 0:
                print(f"Epoch {epoch} | Loss: {total_loss:.4f}")

        print("\nEğitim tamamlandı ✅")

    def predict(self, word_idx):
        probs = self.forward([word_idx])
        return np.argmax(probs), probs

# ===== Deneme =====
# 0: kötü, 1: iyi, 2: berbat, 3: harika
vocab = {"kotu":0, "iyi":1, "berbat":2, "harika":3}

# 0: negatif, 1: pozitif
data = [
    [0],  # kötü
    [2],  # berbat
    [1],  # iyi
    [3]   # harika
]
labels = [0, 0, 1, 1]

model = MiniSentimentTransformer(embed_dim=8, vocab_size=len(vocab), num_classes=2, lr=0.05)
model.train(data, labels)

# Test et
for kelime, idx in vocab.items():
    tahmin, olasilik = model.predict(idx)
    sonuc = "pozitif" if tahmin == 1 else "negatif"
    print(f"{kelime} → {sonuc} ({olasilik})")
