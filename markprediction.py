
# Step 1: Import tools

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Step 2: Load the data
data = pd.read_csv("data.csv")  # save the above CSV as marks.csv
print(data)

# Step 3: Split the data into X (input) and y (output)
X = data[['Hours']]  # hours studied
y = data['Marks']    # marks scored

# Step 4: Train the model
model = LinearRegression()
model.fit(X, y)

# Step 5: Make predictions
predicted_marks = model.predict([[6.5]])
print(f"If a student studies 6.5 hours, predicted marks = {predicted_marks[0]:.2f}")

# Step 6: Visualize
plt.scatter(X, y, color='blue', label='Actual')
plt.plot(X, model.predict(X), color='red', label='Prediction Line')
plt.xlabel("Hours Studied")
plt.ylabel("Marks Scored")
plt.title("Student Marks Prediction")
plt.legend()
plt.show()
