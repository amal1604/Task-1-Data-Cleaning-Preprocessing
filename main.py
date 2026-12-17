
import pandas as pd

df = pd.read_csv("Data/Titanic-Dataset.csv")

print(df.head())

print("Dataset Shape:", df.shape)

df.info()

print("\n MISSING VALUES IN EACH COLUMN")

print(df.isnull().sum())

age_median = df["Age"].median()
df["Age"] = df["Age"].fillna(age_median)


embarked_mode = df["Embarked"].mode()[0]
df["Embarked"] = df["Embarked"].fillna(embarked_mode)
df = df.drop(columns=["Cabin"])
print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())
print("\nCLEANED DATASET")
print(df.head())

df = pd.get_dummies(
    df,
    columns=["Sex", "Embarked"],
    dtype=int
)

print("\nDATASET AFTER ENCODING")
print(df.head())

# Check the data types
print("\nDATA TYPES AFTER ENCODING")
print(df.dtypes)


from sklearn.preprocessing import StandardScaler

numerical_columns = [
    "Age",
    "Fare",
    "Pclass",
    "SibSp",
    "Parch"
]
scaler = StandardScaler()


df[numerical_columns] = scaler.fit_transform(
    df[numerical_columns]
)


print("\nDATASET AFTER STANDARDIZATION")
print(df[numerical_columns].head())

print("\nMEAN AFTER STANDARDIZATION")
print(df[numerical_columns].mean())


import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.boxplot(y=df["Age"])
plt.title("Outliers in Age")

plt.subplot(1, 2, 2)
sns.boxplot(y=df["Fare"])
plt.title("Outliers in Fare")

plt.tight_layout()
plt.show()



Q1_age = df["Age"].quantile(0.25)
Q3_age = df["Age"].quantile(0.75)

IQR_age = Q3_age - Q1_age

lower_age = Q1_age - 1.5 * IQR_age
upper_age = Q3_age + 1.5 * IQR_age


Q1_fare = df["Fare"].quantile(0.25)
Q3_fare = df["Fare"].quantile(0.75)

IQR_fare = Q3_fare - Q1_fare

lower_fare = Q1_fare - 1.5 * IQR_fare
upper_fare = Q3_fare + 1.5 * IQR_fare

before = len(df)

df = df[
    (df["Age"] >= lower_age) &
    (df["Age"] <= upper_age) &
    (df["Fare"] >= lower_fare) &
    (df["Fare"] <= upper_fare)
]

after = len(df)

print("\nOUTLIER REMOVAL RESULTS")
print("Rows before removal:", before)
print("Rows after removal:", after)
print("Outliers removed:", before - after)


df.to_csv("Data/cleaned_titanic.csv", index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY!")

print("Final Dataset Shape:", df.shape)
