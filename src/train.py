"""
Projet 3 — NLP : analyse de sentiment avec un LSTM simple.
Objectif : classifier des critiques de films IMDB (positif/négatif).

Contrairement aux images (projet 2), le texte est une séquence de longueur
variable. Le LSTM lit les mots un par un et garde en mémoire le contexte
au fil de la phrase -- c'est le pont naturel vers les LLMs.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from collections import Counter

torch.manual_seed(42)

# 1. LES DONNEES
# On utilise un sous-échantillon pour que l'entraînement reste rapide
# (le principe reste le même sur 50000 ou 500000 lignes).
df = pd.read_csv("../data/imdb_processed.csv").sample(8000, random_state=42).reset_index(drop=True)
print(f"Dataset : {len(df)} critiques, équilibre des classes :")
print(df["sentiment"].value_counts(), "\n")

texts = df["review"].astype(str).tolist()
labels = df["sentiment"].tolist()

# 2. TOKENISATION & VOCABULAIRE
# Un modèle ne comprend pas les mots -- il faut les transformer en nombres.
# Etape 1 : construire un vocabulaire des mots les plus fréquents.
all_words = " ".join(texts).split()
word_counts = Counter(all_words)
vocab_size = 8000
most_common = word_counts.most_common(vocab_size - 2)  # -2 pour <PAD> et <UNK>

word_to_idx = {"<PAD>": 0, "<UNK>": 1}
for word, _ in most_common:
    word_to_idx[word] = len(word_to_idx)

print(f"Taille du vocabulaire : {len(word_to_idx)} mots\n")

def encode(text, max_len=100):
    """Transforme un texte en une séquence d'indices de longueur fixe."""
    tokens = text.split()[:max_len]
    ids = [word_to_idx.get(w, word_to_idx["<UNK>"]) for w in tokens]
    ids += [word_to_idx["<PAD>"]] * (max_len - len(ids))  # padding si trop court
    return ids

MAX_LEN = 100
X = [encode(t, MAX_LEN) for t in texts]
y = labels

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# On sépare aussi un set de VALIDATION à partir du train.
# Le test reste intouché jusqu'à la toute fin -- la validation sert
# à surveiller l'overfitting PENDANT l'entraînement.
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)

class ReviewsDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(ReviewsDataset(X_train, y_train), batch_size=32, shuffle=True)
val_loader = DataLoader(ReviewsDataset(X_val, y_val), batch_size=32)
test_loader = DataLoader(ReviewsDataset(X_test, y_test), batch_size=32)

# 3. LE MODELE (LSTM)
class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # bidirectional=True : le LSTM lit la phrase dans les deux sens
        # (gauche->droite ET droite->gauche), puis combine les deux mémoires.
        # Utile car le sens d'un mot dépend parfois de ce qui vient APRES
        # (ex: "not good" change tout le sens de "good").
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        # hidden_dim * 2 car on concatène les deux directions
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        # hidden contient [forward_last, backward_last] -> on les concatène
        combined = torch.cat((hidden[-2], hidden[-1]), dim=1)
        out = self.fc(self.dropout(combined))
        return out.squeeze(1)

model = SentimentLSTM(len(word_to_idx))
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)

# 4. ENTRAINEMENT
# EARLY STOPPING : on surveille la loss sur la validation, jamais sur le train.
# Si elle ne s'améliore plus pendant `patience` epochs d'affilée, on arrête
# et on restaure les poids du meilleur epoch -- pas les derniers.
patience = 3
best_val_loss = float("inf")
epochs_without_improvement = 0
best_state = None
max_epochs = 20

for epoch in range(max_epochs):
    model.train()
    total_loss = 0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    scheduler.step()
    train_loss = total_loss / len(train_loader)

    # Evaluation sur la validation (pas de gradient, pas d'apprentissage ici)
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            outputs = model(batch_X)
            val_loss += criterion(outputs, batch_y).item()
    val_loss /= len(val_loader)

    print(f"Epoch {epoch+1}/{max_epochs} - train_loss: {train_loss:.4f} - val_loss: {val_loss:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping déclenché à l'epoch {epoch+1} (val_loss ne s'améliore plus).")
            break

# On restaure les poids du MEILLEUR epoch, pas ceux du dernier
model.load_state_dict(best_state)

# 5. EVALUATION
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for batch_X, batch_y in test_loader:
        outputs = model(batch_X)
        preds = (torch.sigmoid(outputs) > 0.5).float()
        correct += (preds == batch_y).sum().item()
        total += batch_y.size(0)

print(f"\nAccuracy sur le test : {correct/total:.3f}")

# Exemple concret
example = texts[0]
example_encoded = torch.tensor([encode(example, MAX_LEN)])
with torch.no_grad():
    proba = torch.sigmoid(model(example_encoded)).item()
print(f"\nExemple : \"{example[:80]}...\"")
print(f"Vrai label : {'positif' if labels[0]==1 else 'négatif'} | Proba prédite (positif) : {proba:.3f}")
