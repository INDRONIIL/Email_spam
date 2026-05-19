import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer

emails = [
    "Win money now",
    "Limited offer just for you",
    "Hello how are you",
    "Let's meet tomorrow",
    "Claim your free prize",
    "Are you coming to class",
]

labels = [1,1,0,0,1,0] #spam=1,no_spam=0

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.2, random_state=42
)
model = LogisticRegression()
model.fit(X_train,y_train)

predictions = model.predict(X_test)

print("Predictions:", predictions)
print("Actual:", y_test)

accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)