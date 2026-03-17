#2a: Xây dựng dataset 1000 người và lưu file CSV
import pandas as pd
import numpy as np
import os

# Số lượng mẫu
n = 1000

# Danh sách nghề nghiệp
jobs = ['student', 'engineer', 'teacher', 'doctor', 'worker', 'artist', 'business']

# Tạo dữ liệu
data = {
    'job': np.random.choice(jobs, n),
    'age': np.random.randint(18, 60, n),
    'height': np.random.randint(150, 190, n),  # cm
    'weight': np.random.randint(45, 100, n)    # kg
}

df = pd.DataFrame(data)

# Tạo thư mục nếu chưa có
os.makedirs(r'C:\DATA', exist_ok=True)

# Lưu file CSV
file_path = r'C:\DATA\data_4.1.csv'
df.to_csv(file_path, index=False)

print("Dataset đã được tạo và lưu tại:", file_path)
print(df.head())