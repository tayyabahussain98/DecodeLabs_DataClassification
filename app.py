import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# ── PAGE CONFIG ──
st.set_page_config(
    page_title="Iris Flower Classification", page_icon="🌸", layout="centered"
)

# ── TITLE ──
st.title("🌸 Iris Flower Classification")
st.caption("Built by Tayyaba Hussain — DecodeLabs AI Internship | Project 2")
st.divider()

# ── LOAD DATA ──
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="species")
target_names = iris.target_names

# ── SHOW DATASET ──
st.subheader("📊 Dataset Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Total Samples", "150")
col2.metric("Features", "4")
col3.metric("Classes", "3")

st.dataframe(X, use_container_width=True)
st.divider()

# ── FLOWER IMAGES ──
st.subheader("🌸 Meet the Flowers")
col1, col2, col3 = st.columns(3)

with col1:
    st.info("🌸 **Iris Setosa**")
    st.write("📏 Sepal Length: 4.9 - 5.8 cm")
    st.write("📏 Sepal Width: 3.0 - 4.4 cm")
    st.write("🌿 Petal Length: 1.0 - 1.9 cm")
    st.write("🌿 Petal Width: 0.1 - 0.6 cm")
    st.success("Smallest petals!")

with col2:
    st.info("🌿 **Iris Versicolor**")
    st.write("📏 Sepal Length: 4.9 - 7.0 cm")
    st.write("📏 Sepal Width: 2.0 - 3.4 cm")
    st.write("🌿 Petal Length: 3.0 - 5.1 cm")
    st.write("🌿 Petal Width: 1.0 - 1.8 cm")
    st.warning("Medium size!")

with col3:
    st.info("🌺 **Iris Virginica**")
    st.write("📏 Sepal Length: 4.9 - 7.9 cm")
    st.write("📏 Sepal Width: 2.2 - 3.8 cm")
    st.write("🌿 Petal Length: 4.5 - 6.9 cm")
    st.write("🌿 Petal Width: 1.4 - 2.5 cm")
    st.error("Largest petals!")

st.divider()

# ── SPLIT DATA ──
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── SCALE DATA ──
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ── TRAIN MODEL ──
st.subheader("⚙️ Model Training")
k = st.slider("Select K Value (Number of Neighbors)", 1, 15, 5)

model = KNeighborsClassifier(n_neighbors=k)
model.fit(X_train_scaled, y_train)
predictions = model.predict(X_test_scaled)

# ── RESULTS ──
accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="weighted")

st.divider()
st.subheader("📈 Model Performance")
col1, col2 = st.columns(2)
col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("F1 Score", f"{f1:.4f}")

# ── CLASSIFICATION REPORT ──
st.divider()
st.subheader("📋 Classification Report")
report = classification_report(
    y_test, predictions, target_names=target_names, output_dict=True
)
st.dataframe(pd.DataFrame(report).transpose())

# ── CONFUSION MATRIX ──
st.subheader("🔢 Confusion Matrix")
cm = confusion_matrix(y_test, predictions)
fig, ax = plt.subplots(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=target_names,
    yticklabels=target_names,
    cmap="Blues",
    ax=ax,
)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

# ── PREDICT NEW FLOWER ──
st.divider()
st.subheader("🌸 Predict a New Flower")

# Sample presets
samples = {
    "Custom (Enter Manually)": [5.4, 3.4, 1.3, 0.2],
    "🌸 Setosa Sample": [5.1, 3.5, 1.4, 0.2],
    "🌿 Versicolor Sample": [6.0, 2.9, 4.5, 1.5],
    "🌺 Virginica Sample": [6.5, 3.0, 5.2, 2.0],
}

selected = st.selectbox(
    "Select a Sample Flower or Enter Custom Values:", list(samples.keys())
)
preset = samples[selected]

st.write("Adjust measurements if needed:")
col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input("Sepal Length (cm)", 4.0, 8.0, float(preset[0]))
    sepal_width = st.number_input("Sepal Width (cm)", 2.0, 5.0, float(preset[1]))
with col2:
    petal_length = st.number_input("Petal Length (cm)", 1.0, 7.0, float(preset[2]))
    petal_width = st.number_input("Petal Width (cm)", 0.1, 3.0, float(preset[3]))

if st.button("🔍 Predict Species"):
    new_flower = [[sepal_length, sepal_width, petal_length, petal_width]]
    new_flower_scaled = scaler.transform(new_flower)
    prediction = model.predict(new_flower_scaled)
    species = target_names[prediction[0]]
    st.success(f"🌸 Predicted Species: **{species.upper()}**")
