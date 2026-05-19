from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer #This converts text (emails) into numbers (vectors) so a machine learning model can understand them.

emails = [
    "Win money now",
    "Limited offer just for you",
    "Hello how are you",
    "Let's meet tomorrow",
    "Claim your free prize",
    "Are you coming to class",
]

labels = [1,1,0,0,1,0]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

X_train,X_test,y_train,y_test = train_test_split(X,labels,test_size=0.3,random_state=42)

model = LogisticRegression()
model.fit(X_train,y_train)

prediction = model.predict(X_test)
print(prediction)

accuracy = model.score(X_test,y_test)
print(accuracy)