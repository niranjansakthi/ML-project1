import pandas as pd
import numpy as np

# Load dataset
data = pd.read_csv("Project-1/DigitalAd_dataset.csv")

# Splitting inputs and output
X = data.iloc[:, :-1].values
Y = data.iloc[:, -1].values

# Train-test split
from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.25, random_state=0
)

# Feature Scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Logistic Regression Model
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(random_state=0)
model.fit(X_train, Y_train)

# User Input Prediction
age = int(input("Enter your age: "))
salary = int(input("Enter your salary: "))

newCust = np.array([[age, salary]])
result = model.predict(sc.transform(newCust))

if result[0] == 1:
    print("Customer will Buy")
else:
    print("Customer won't Buy")

# Model Evaluation
y_pred = model.predict(X_test)

print("\nPredicted vs Actual:")
print(np.concatenate((y_pred.reshape(len(y_pred),1),
                      Y_test.reshape(len(Y_test),1)), axis=1))

from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(Y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

print("Accuracy of the Model: {:.2f}%".format(accuracy_score(Y_test, y_pred) * 100))
