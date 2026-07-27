import numpy as np
import pandas as pd

with np.load("data/clip_embeddings/clip_train.npz") as data:
    # Grab the first 100 samples
    embeddings = data["embeddings"][:100]
    label_a = data["label_a"][:100]
    label_b = data["label_b"][:100]

# Create a clean DataFrame
df = pd.DataFrame(embeddings)
df.insert(0, "label_b", label_b)
df.insert(0, "label_a", label_a)

# Save to CSV
df.to_csv("readable_sample.csv", index=False)
print("Saved readable_sample.csv with labels and embeddings!")