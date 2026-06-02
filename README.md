# 🌸 Iris Flower Classification

**DecodeLabs AI Internship — Project 2**
Built by **Tayyaba Hussain**

---

## 📌 About the Project
An interactive Machine Learning web app that classifies Iris flowers into 3 species — Setosa, Versicolor, and Virginica — based on sepal and petal measurements using the K-Nearest Neighbors (KNN) algorithm.

---

## 🌸 Flower Species
| Species | Petal Size |
|---------|-----------|
| Iris Setosa | Smallest |
| Iris Versicolor | Medium |
| Iris Virginica | Largest |

---

## ⚙️ How It Works
1. Iris dataset is loaded with 150 samples and 4 features
2. Data is split into 80% training and 20% testing
3. Features are scaled using StandardScaler
4. KNN model is trained on the scaled data
5. Accuracy, F1 Score, Classification Report and Confusion Matrix are displayed
6. User can enter custom measurements to predict the species of any flower

---

## 📈 Model Performance
- **Accuracy:** 100%
- **F1 Score:** 1.0000
- **Algorithm:** K-Nearest Neighbors (KNN)
- **Best K Value:** 5

---

## 🛠️ Technologies Used
- Python
- Streamlit
- Scikit-learn
- Pandas
- Matplotlib
- Seaborn

---

## 🚀 How to Run

# Install dependencies
```bash
pip install streamlit scikit-learn pandas matplotlib seaborn
```

# Run with Python
```bash
streamlit run app.py
```

# Or if using uv package manager
```bash
uv run streamlit run app.py
```
