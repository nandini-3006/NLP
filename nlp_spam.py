import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import string

data = {
    "message": [
        "Win money now",
        "Call me later",
        "Free prize waiting",
        "Let's go for dinner",
        "Claim your reward now",
        "Are you coming today",
        "Win cash win prizes",
        "See you tomorrow"
    ],
    "label": [1, 0, 1, 0, 1, 0, 1, 0]   # 1 = spam, 0 = ham
}

df = pd.DataFrame(data)
def clean_text(text):
    text = text.lower()  # lowercase
    text = ''.join([char for char in text if char not in string.punctuation])  # remove punctuation
    return text

df["clean_msg"] = df["message"].apply(clean_text)
X = df["clean_msg"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
vectorizer = CountVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


model = MultinomialNB()
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))

test_msg = ["Free cash waiting for you"]
test_msg_clean = [clean_text(test_msg[0])]

test_vec = vectorizer.transform(test_msg_clean)
prediction = model.predict(test_vec)

if prediction[0] == 1:
    print("Spam 🚫")
else:
    print("Not Spam ✅")