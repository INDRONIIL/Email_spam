import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report


df = pd.read_csv("spam_ham_dataset.csv")

df.drop("Unnamed: 0", axis=1, inplace=True)

X = df["text"]
y = df["label_num"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

pipeline = Pipeline([
    ("vectorizer", CountVectorizer(stop_words="english")),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

sample_emails = [
    "Congratulations! You won a free iPhone. Click now.",
    "Dear student, your Data Science class starts tomorrow at 10 AM."
]

predictions = pipeline.predict(sample_emails)

for email, pred in zip(sample_emails, predictions):
    print("\nEmail:", email)

    if pred == 1:
        print("Prediction: SPAM")
    else:
        print("Prediction: HAM")