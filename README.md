# 🍓 Fruit Freshness Classifier

This project is part of the **HamiSkills Machine Learning Internship – Week 3 Task**.  
It is a **Convolutional Neural Network (CNN)** that classifies fruits as **Fresh 🍃** or **Rotten 🍂** using images.
 Developed by **Farhio Hassan Abdulle**

---

## 📖 Project Overview

Hami MiniMarket wants to automatically detect whether fruits are fresh or spoiled using image recognition.  
This project trains a CNN on a **public fruit dataset** (strawberries, peaches, pomegranates) and provides a **Streamlit app** for real-time predictions.

---

## 🗂 Dataset

- **Source:** [Fruit Freshness Classification Dataset – Mendeley Data](https://data.mendeley.com/)
- **Total images:** 1500  
  - 250 fresh strawberries, 250 rotten strawberries  
  - 250 fresh peaches, 250 rotten peaches  
  - 250 fresh pomegranates, 250 rotten pomegranates  
- **Image size:** 300x300 JPGs with white backgrounds  

---

## 🖥 Project Structure

project_folder/
│
├── fruite-fresh.py          # Training script for CNN model
├── app.py                   # Streamlit app for predictions
├── fruit_fresh_model.h5     # Trained CNN model file (saved after training)
├── data/                    # Sample images for testing (JPG/PNG)
│   ├── peach/
│   ├── strawberry/
│   └── pomegranate/
├── README.md                # Project documentation (this file)
└── requirements.txt         # Python dependencies


🚀 How to Run Train the model
python fruite-fresh.py

Run the Streamlit app
streamlit run app.py

🧠 Model Architecture

Input: 224x224x3 images

Conv2D + MaxPooling layers:

Conv2D(32) → MaxPooling2D

Conv2D(64) → MaxPooling2D

Conv2D(128) → MaxPooling2D

Flatten

Dense(128) + Dropout(0.5)

Output: Dense(1) with Sigmoid (binary classification)

📊 Evaluation Metrics

Accuracy: ~87% (example, depending on your run)

Precision, Recall, F1-score: included in classification report

Confusion Matrix: visualized in training script with Seaborn heatmap
🖼 Sample Predictions

🖥️ Streamlit Dashboard Features

✅ Upload fruit image (JPG/PNG)
✅ Predict freshness using both models
✅ Visual confidence comparison (bar chart)
✅ Highlight model agreement/disagreement
✅ Display test metrics (Accuracy, Precision, Recall)

🧰 Technologies Used

| Category      | Libraries / Tools                   |
| ------------- | ----------------------------------- |
| Deep Learning | TensorFlow / Keras                  |
| Web App       | Streamlit                           |
| Visualization | Plotly Express, Matplotlib, Seaborn |
| Data Handling | Pandas, NumPy                       |



You can view sample predictions in fruite-fresh.py or by uploading images in app.py.

Misclassified images are also displayed in the training script for evaluation purposes.

Sample images can be placed in the samples/ folder for testing.

📝 Author

Farhio Hassan Abdulle – HamiSkills ML Internship Week 3