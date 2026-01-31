import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import seaborn as sns


dataset = sns.load_dataset('tips')


dataset.to_csv('tips.csv', index=False)


data = pd.read_csv('tips.csv')
df = pd.DataFrame(data)


total_bill = df[['total_bill']]   
tip = df['tip']                   


bill_train, bill_test, tip_train, tip_test = train_test_split(
    total_bill, tip, test_size=0.25, random_state=42
)


model = LinearRegression()
model.fit(bill_train, tip_train)

m = model.coef_[0]
c = model.intercept_

print(f"Linear Regression Equation: Tip = {m:.2f} × Total_Bill + {c:.2f}")


user_bill = float(input("Enter total bill amount: "))
user_bill_df = pd.DataFrame({'total_bill': [user_bill]})


predicted_tip = model.predict(user_bill_df)
print(f"Predicted tip amount: {predicted_tip[0]:.2f}")
