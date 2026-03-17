# ===============
# Nguyễn Duy Sơn
# B23DCCN720
# ===============

# ---------------------------------------------------------
# IMPORT TOÀN BỘ THƯ VIỆN CẦN THIẾT
# ---------------------------------------------------------
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, Flatten, SimpleRNN, LSTM, Input

import warnings
warnings.filterwarnings('ignore') # Ẩn các cảnh báo để terminal sạch đẹp hơn khi chấm điểm

# ==============================================================================
# HÀM CHO TỪNG PHẦN
# ==============================================================================

def phan_2b():
    print("\n" + "="*80)
    print(">>> ĐANG CHẠY PHẦN 2B: HIỂN THỊ PHÂN PHỐI CỦA DATASET (3 DẠNG)")
    print("="*80)
    
    df = pd.read_csv(r'C:\DATA\data_4.1.csv')

    plt.figure(figsize=(18, 5))

    # 1. Histogram tuổi
    plt.subplot(1, 3, 1)
    sns.histplot(df['age'], bins=15, kde=True)
    plt.title('Phan phoi tuoi')

    # 2. Boxplot
    plt.subplot(1, 3, 2)
    sns.boxplot(data=df[['height', 'weight']])
    plt.title('Boxplot chieu cao va can nang')

    # 3. Countplot nghề nghiệp
    plt.subplot(1, 3, 3)
    sns.countplot(x='job', data=df)
    plt.title('Phan phoi nghe nghiep')
    plt.xticks(rotation=45)

    plt.tight_layout()
    print("[THÔNG BÁO] Đang hiển thị biểu đồ Phần 2B. Vui lòng TẮT CỬA SỔ BIỂU ĐỒ để tiếp tục chạy Phần 2C...")
    plt.show()

def phan_2c():
    print("\n" + "="*80)
    print(">>> ĐANG CHẠY PHẦN 2C: 5 MÔ HÌNH MACHINE LEARNING VÀ PHÂN LOẠI BMI")
    print("="*80)
    
    df = pd.read_csv(r'C:\DATA\data_4.1.csv')

    df['BMI'] = df['weight'] / ((df['height'] / 100) ** 2)

    def classify_bmi(bmi):
        if bmi < 18.5:
            return 'Underweight'
        elif bmi < 25:
            return 'Normal'
        else:
            return 'Overweight'

    df['label'] = df['BMI'].apply(classify_bmi)

    job_encoder = LabelEncoder()
    df['job_encoded'] = job_encoder.fit_transform(df['job'])

    X = df[['job_encoded', 'age', 'height', 'weight']]
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf')
    }

    print("KET QUA 5 MO HINH MACHINE LEARNING\n")

    for name, model in models.items():
        if name in ['Logistic Regression', 'KNN', 'SVM']:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)

        print(f"Model: {name}")
        print(f"Accuracy: {acc:.4f}")
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
        print("-" * 60)

    print("\nDU LIEU MAU SAU KHI XU LY:")
    print(df[['job', 'age', 'height', 'weight', 'BMI', 'label']].head())

def phan_2d():
    print("\n" + "="*80)
    print(">>> ĐANG CHẠY PHẦN 2D: XÂY DỰNG MÔ HÌNH DEEP LEARNING (CNN, RNN, LSTM - 5 LỚP)")
    print("="*80)
    
    df = pd.read_csv(r'C:\DATA\data_4.1.csv')

    df['BMI'] = df['weight'] / ((df['height'] / 100) ** 2)

    def classify_bmi(bmi):
        if bmi < 18.5:
            return 'Underweight'
        elif bmi < 25:
            return 'Normal'
        else:
            return 'Overweight'

    df['label'] = df['BMI'].apply(classify_bmi)

    job_encoder = LabelEncoder()
    df['job_encoded'] = job_encoder.fit_transform(df['job'])

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['label'])

    X = df[['job_encoded', 'age', 'height', 'weight']]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    # 6. MODEL CNN
    cnn_model = Sequential([
        Conv1D(32, 2, activation='relu', input_shape=(4,1)),
        Conv1D(64, 2, activation='relu'),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(3, activation='softmax')
    ])
    cnn_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # 7. MODEL RNN
    rnn_model = Sequential([
        SimpleRNN(32, return_sequences=True, input_shape=(4,1)),
        SimpleRNN(64),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(3, activation='softmax')
    ])
    rnn_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # 8. MODEL LSTM
    lstm_model = Sequential([
        LSTM(32, return_sequences=True, input_shape=(4,1)),
        LSTM(64),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(3, activation='softmax')
    ])
    lstm_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # 9. Train model
    print("\nTraining CNN...")
    cnn_model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

    print("Training RNN...")
    rnn_model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

    print("Training LSTM...")
    lstm_model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

    # 10. Danh gia
    cnn_acc = cnn_model.evaluate(X_test, y_test, verbose=0)[1]
    rnn_acc = rnn_model.evaluate(X_test, y_test, verbose=0)[1]
    lstm_acc = lstm_model.evaluate(X_test, y_test, verbose=0)[1]

    print("\nKET QUA DEEP LEARNING:")
    print(f"CNN Accuracy: {cnn_acc:.4f}")
    print(f"RNN Accuracy: {rnn_acc:.4f}")
    print(f"LSTM Accuracy: {lstm_acc:.4f}")

def phan_2e():
    print("\n" + "="*80)
    print(">>> ĐANG CHẠY PHẦN 2E: SO SÁNH & ĐÁNH GIÁ CÁC MÔ HÌNH (Accuracy, MAE, MSE, RMSE)")
    print("="*80)
    
    df = pd.read_csv(r'C:\DATA\data_4.1.csv')

    df['BMI'] = df['weight'] / ((df['height'] / 100) ** 2)

    def classify_bmi(bmi):
        if bmi < 18.5:
            return 'Underweight'
        elif bmi < 25:
            return 'Normal'
        else:
            return 'Overweight'

    df['label'] = df['BMI'].apply(classify_bmi)

    job_encoder = LabelEncoder()
    df['job_encoded'] = job_encoder.fit_transform(df['job'])

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['label'])

    X = df[['job_encoded', 'age', 'height', 'weight']]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_dl = X_train_scaled.reshape(X_train_scaled.shape[0], X_train_scaled.shape[1], 1)
    X_test_dl = X_test_scaled.reshape(X_test_scaled.shape[0], X_test_scaled.shape[1], 1)

    def calculate_metrics(y_true, y_pred):
        acc = accuracy_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        return acc, mae, mse, rmse

    results = []

    ml_models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf')
    }

    print("DANH GIA CAC MO HINH MACHINE LEARNING\n")

    for name, model in ml_models.items():
        if name in ['Logistic Regression', 'KNN', 'SVM']:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        acc, mae, mse, rmse = calculate_metrics(y_test, y_pred)
        results.append([name, acc, mae, mse, rmse])

        print(f"Model: {name}")
        print(f"Accuracy: {acc:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print("-" * 60)

    # CNN
    cnn_model = Sequential([
        Input(shape=(4, 1)),
        Conv1D(32, 2, activation='relu'),
        Conv1D(64, 2, activation='relu'),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(3, activation='softmax')
    ])
    cnn_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    print("\nTraining CNN...")
    cnn_model.fit(X_train_dl, y_train, epochs=10, batch_size=32, verbose=0)
    y_pred_cnn = np.argmax(cnn_model.predict(X_test_dl, verbose=0), axis=1)
    acc, mae, mse, rmse = calculate_metrics(y_test, y_pred_cnn)
    results.append(['CNN', acc, mae, mse, rmse])
    print("\nModel: CNN")
    print(f"Accuracy: {acc:.4f}\nMAE: {mae:.4f}\nMSE: {mse:.4f}\nRMSE: {rmse:.4f}")
    print("-" * 60)

    # RNN
    rnn_model = Sequential([
        Input(shape=(4, 1)),
        SimpleRNN(32, return_sequences=True),
        SimpleRNN(64),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(3, activation='softmax')
    ])
    rnn_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    print("Training RNN...")
    rnn_model.fit(X_train_dl, y_train, epochs=10, batch_size=32, verbose=0)
    y_pred_rnn = np.argmax(rnn_model.predict(X_test_dl, verbose=0), axis=1)
    acc, mae, mse, rmse = calculate_metrics(y_test, y_pred_rnn)
    results.append(['RNN', acc, mae, mse, rmse])
    print("\nModel: RNN")
    print(f"Accuracy: {acc:.4f}\nMAE: {mae:.4f}\nMSE: {mse:.4f}\nRMSE: {rmse:.4f}")
    print("-" * 60)

    # LSTM
    lstm_model = Sequential([
        Input(shape=(4, 1)),
        LSTM(32, return_sequences=True),
        LSTM(64),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(3, activation='softmax')
    ])
    lstm_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    print("Training LSTM...")
    lstm_model.fit(X_train_dl, y_train, epochs=10, batch_size=32, verbose=0)
    y_pred_lstm = np.argmax(lstm_model.predict(X_test_dl, verbose=0), axis=1)
    acc, mae, mse, rmse = calculate_metrics(y_test, y_pred_lstm)
    results.append(['LSTM', acc, mae, mse, rmse])
    print("\nModel: LSTM")
    print(f"Accuracy: {acc:.4f}\nMAE: {mae:.4f}\nMSE: {mse:.4f}\nRMSE: {rmse:.4f}")
    print("-" * 60)

    result_df = pd.DataFrame(results, columns=['Model', 'Accuracy', 'MAE', 'MSE', 'RMSE'])
    result_df = result_df.sort_values(by='Accuracy', ascending=False)

    print("\nBANG SO SANH CAC MO HINH")
    print(result_df.to_string(index=False))

    best_model = result_df.iloc[0]
    print("\nMO HINH TOT NHAT:")
    print(f"Model: {best_model['Model']}")
    print(f"Accuracy: {best_model['Accuracy']:.4f}")
    print(f"MAE: {best_model['MAE']:.4f}")
    print(f"MSE: {best_model['MSE']:.4f}")
    print(f"RMSE: {best_model['RMSE']:.4f}")

def phan_2f():
    print("\n" + "="*80)
    print(">>> ĐANG CHẠY PHẦN 2F: TRỰC QUAN HÓA VỚI ≥ 5 DẠNG KHÁC NHAU")
    print("="*80)
    
    df = pd.read_csv(r'C:\DATA\data_4.1.csv')
    df['BMI'] = df['weight'] / ((df['height'] / 100) ** 2)

    def classify_bmi(bmi):
        if bmi < 18.5: return 'Underweight'
        elif bmi < 25: return 'Normal'
        else: return 'Overweight'

    df['label'] = df['BMI'].apply(classify_bmi)

    print("[THÔNG BÁO] Đang hiển thị 5 biểu đồ của Phần 2F. Hãy đóng từng cửa sổ biểu đồ để tiếp tục...")
    
    # 1. Histogram
    plt.figure()
    plt.hist(df['age'], bins=15)
    plt.title('Histogram tuoi')
    plt.xlabel('Age')
    plt.ylabel('Tan suat')
    plt.show()

    # 2. Boxplot
    plt.figure()
    plt.boxplot([df['height'], df['weight']], labels=['Height', 'Weight'])
    plt.title('Boxplot chieu cao va can nang')
    plt.show()

    # 3. Bar chart
    plt.figure()
    job_counts = df['job'].value_counts()
    plt.bar(job_counts.index, job_counts.values)
    plt.title('Phan bo nghe nghiep')
    plt.xticks(rotation=45)
    plt.show()

    # 4. Scatter plot
    plt.figure()
    plt.scatter(df['height'], df['weight'])
    plt.title('Scatter chieu cao vs can nang')
    plt.xlabel('Height')
    plt.ylabel('Weight')
    plt.show()

    # 5. Pie chart
    plt.figure()
    label_counts = df['label'].value_counts()
    plt.pie(label_counts.values, labels=label_counts.index, autopct='%1.1f%%')
    plt.title('Ty le BMI')
    plt.show()

def phan_2g():
    print("\n" + "="*80)
    print(">>> ĐANG CHẠY PHẦN 2G: TRIỂN KHAI MÔ HÌNH NHẬP LIỆU TỪ NGƯỜI DÙNG")
    print("="*80)
    
    df = pd.read_csv(r'C:\DATA\data_4.1.csv')
    df['BMI'] = df['weight'] / ((df['height'] / 100) ** 2)

    def classify_bmi(bmi):
        if bmi < 18.5: return 'Underweight'
        elif bmi < 25: return 'Normal'
        else: return 'Overweight'

    df['label'] = df['BMI'].apply(classify_bmi)

    job_encoder = LabelEncoder()
    df['job_encoded'] = job_encoder.fit_transform(df['job'])
    
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['label'])
    
    X = df[['job_encoded', 'age', 'height', 'weight']]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    try:
        with open(r'C:\DATA\kb_healthGuide.json', 'r', encoding='utf-8') as f:
            kb = json.load(f)
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file 'kb_healthGuide.json' trong C:\\DATA\\. Vui lòng kiểm tra lại!")
        return

    # =========================================================
    # ĐÃ THÊM GỢI Ý VÀO DÒNG NHẬP NGHỀ NGHIỆP DƯỚI ĐÂY
    # =========================================================
    print("=== NHAP THONG TIN NGUOI DUNG ===")
    job = input("Nhap nghe nghiep (VD: doctor, engineer,...): ").strip().lower()
    age = int(input("Nhap tuoi: "))
    height = float(input("Nhap chieu cao (cm): "))
    weight = float(input("Nhap can nang (kg): "))

    available_jobs = list(job_encoder.classes_)

    if job not in available_jobs:
        print("\nNghe nghiep khong ton tai trong dataset.")
        print("Vui long chon mot trong cac nghe sau:")
        for j in available_jobs:
            print("-", j)
    else:
        job_encoded = job_encoder.transform([job])[0]

        input_data = pd.DataFrame([{
            'job_encoded': job_encoded,
            'age': age,
            'height': height,
            'weight': weight
        }])

        input_scaled = scaler.transform(input_data)
        pred = model.predict(input_scaled)[0]
        pred_label = label_encoder.inverse_transform([pred])[0]
        bmi = weight / ((height / 100) ** 2)
        guide = kb['health_guides'][pred_label]

        print("\n=== KET QUA DU DOAN ===")
        print(f"Nghe nghiep: {job}")
        print(f"Tuoi: {age}")
        print(f"Chieu cao: {height} cm")
        print(f"Can nang: {weight} kg")
        print(f"BMI: {bmi:.2f}")
        print(f"Tinh trang: {pred_label}")

        print("\n=== HUONG DAN SUC KHOE ===")
        print("Tieu de:", guide['title'])
        print("Luu y:", guide['risk_note'])
        print("Loi khuyen:")
        for i, advice in enumerate(guide['advice'], 1):
            print(f"{i}. {advice}")
# ==============================================================================
# CHẠY LẦN LƯỢT TỪ B ĐẾN G
# ==============================================================================
if __name__ == "__main__":
    phan_2b()
    phan_2c()
    phan_2d()
    phan_2e()
    phan_2f()
    phan_2g()
    
    print("\n" + "="*80)
    print("HOÀN THÀNH TOÀN BỘ CHƯƠNG TRÌNH TỪ B ĐẾN G!")
    print("="*80)