import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

data = pd.read_csv("C:\\Users\\pandh\\Downloads\\StudentPerformance\\loginofspas\\dataset\\students.csv")

X = data.drop("placed", axis=1)
y = data["placed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=5,
    random_state=42
)

model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

joblib.dump(model, "saved_model/spas_model.pkl")