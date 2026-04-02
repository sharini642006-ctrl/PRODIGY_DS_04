import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ============================
# Step 1: Load Dataset
# ============================
data = pd.read_csv("twitter_training.csv")
print("Dataset Shape:", data.shape)
print(data.head())

# ============================
# Step 2: Features and Target
# ============================
X = data["text"]
y = data["sentiment"]

# ============================
# Step 3: Train-Test Split
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ============================
# Step 4: Text Vectorization
# ============================
vectorizer = CountVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ============================
# Step 5: Build Model
# ============================
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# ============================
# Step 6: Evaluate Model
# ============================
y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ============================
# Step 7: Visualize Sentiment Distribution
# ============================
plt.figure(figsize=(8,6))
sns.countplot(x="sentiment", data=data)
plt.title("Sentiment Distribution in Dataset")
plt.savefig("results/sentiment_distribution.png")
plt.show()
