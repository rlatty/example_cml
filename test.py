import pickle
import numpy as np
from sklearn.metrics import accuracy_score

# load the model
model = pickle.load(open("models/model.pkl", "rb"))

# load the test dataset
X_test = np.genfromtxt("data/test_features.csv")
y_test = np.genfromtxt("data/test_labels.csv")

# do an inference pass with the model
y_hat = model.predict(X_test)

# compute the accuracy on the test dataset
acc = accuracy_score(y_true=y_test, y_pred=y_hat)
print(f"Test accuracy: {100.0 * acc:.1f}%")