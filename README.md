# 🏥 Hệ thống Phân loại BMI & Tư vấn Sức khỏe Thông minh (AIHealth)

**Tác giả:** Nguyễn Duy Sơn (B23DCCN720)

## 📖 Giới thiệu

Dự án **AIHealth** là một hệ thống toàn diện áp dụng **Machine Learning** và **Deep Learning** để giải quyết bài toán theo dõi sức khỏe cá nhân. Hệ thống tự động hóa quy trình từ việc xử lý dữ liệu, học máy để dự đoán chỉ số BMI, đến việc tra cứu cơ sở tri thức để đưa ra lời khuyên y tế phù hợp.

Điểm nổi bật của dự án là sự kết hợp giữa **Mô hình Dự đoán (AI)** và **Hệ chuyên gia (Knowledge Base)** để tạo ra một trợ lý sức khỏe ảo.

---

## 🗂 Các thành phần của dự án

Dự án được chia thành các module xử lý chuyên biệt:

### 1. Module Dữ liệu & Tri thức

- **`2a.data.py`**:
  - **Chức năng:** Giả lập dữ liệu dân cư.
  - **Output:** Tạo ra file `data_4.1.csv` chứa 1000 bản ghi về độ tuổi, nghề nghiệp, chiều cao, cân nặng.
- **`data_json.py`**:
  - **Chức năng:** Xây dựng "bộ não" y học cho hệ thống.
  - **Output:** Tạo file `kb_healthGuide.json` chứa các công thức tính BMI chuẩn quốc tế và các lời khuyên sức khỏe cho từng nhóm đối tượng (Thiếu cân, Bình thường, Thừa cân).

### 2. Module Phân tích & Huấn luyện (`DL01_sonnd.py`)

Đây là trái tim của dự án, thực hiện tuần tự các tác vụ sau:

- **📊 Phần 2B (EDA):** Phân tích khám phá dữ liệu. Vẽ các biểu đồ Histogram, Boxplot để hiểu phân phối tuổi, chiều cao, cân nặng.
- **🤖 Phần 2C (Machine Learning):** Huấn luyện và đánh giá 5 thuật toán cổ điển:
  - Logistic Regression
  - K-Nearest Neighbors (KNN)
  - Decision Tree
  - Random Forest
  - Support Vector Machine (SVM)
- **🧠 Phần 2D (Deep Learning):** Xây dựng các kiến trúc mạng nơ-ron tiên tiến:
  - Mạng nơ-ron tích chập 1 chiều (1D-CNN)
  - Mạng nơ-ron hồi quy (Simple RNN & LSTM)
- **📈 Phần 2E & 2F (Evaluation):** So sánh hiệu năng giữa 8 mô hình dựa trên các chỉ số: `Accuracy`, `MAE`, `MSE`, `RMSE` và trực quan hóa kết quả.
- **💡 Phần 2G (Application):** Ứng dụng Console tương tác.
  - Nhập thông tin cá nhân.
  - Dự đoán phân loại BMI bằng mô hình tốt nhất.
  - Truy xuất lời khuyên từ `kb_healthGuide.json`.

---

## ⚙️ Cài đặt và Yêu cầu

### Yêu cầu hệ thống

- **Python:** Phiên bản 3.7 trở lên.
- **Thư viện:** Cần cài đặt các gói phụ thuộc sau:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
```

### Cấu hình thư mục

Dự án mặc định sử dụng đường dẫn `C:\DATA` để lưu trữ dữ liệu.

> **Lưu ý:** Nếu bạn không sử dụng Windows hoặc không muốn lưu ở ổ C, vui lòng tìm và thay thế đường dẫn `C:\DATA` trong mã nguồn bằng đường dẫn mong muốn của bạn.

---

## 🚀 Hướng dẫn Sử dụng

Để chạy toàn bộ hệ thống, hãy thực hiện theo trình tự sau:

**Bước 1: Khởi tạo dữ liệu**
Chạy hai script để tạo cơ sở dữ liệu và cơ sở tri thức:

```bash
python 2a.data.py
python data_json.py
```

_Kết quả: Hai file `data_4.1.csv` và `kb_healthGuide.json` sẽ xuất hiện trong thư mục `C:\DATA`._

**Bước 2: Huấn luyện và Chạy ứng dụng**
Khởi chạy script chính:

```bash
python DL01_sonnd.py
```

Chương trình sẽ lần lượt:

1.  Hiển thị các biểu đồ phân tích dữ liệu.
2.  In ra màn hình kết quả huấn luyện của từng mô hình.
3.  Cuối cùng, chương trình sẽ dừng ở màn hình nhập liệu. Bạn hãy nhập thông tin theo yêu cầu để nhận tư vấn sức khỏe.

---

## 📋 Kết quả mong đợi

Sau khi chạy xong, bạn sẽ nhận được:

1.  Báo cáo chi tiết về độ chính xác của các mô hình (thường > 90% với dữ liệu giả lập).
2.  Biểu đồ so sánh trực quan giúp dễ dàng chọn ra mô hình tối ưu.
3.  Một trợ lý ảo đơn giản ngay trên màn hình dòng lệnh (Terminal).

---

_Dự án thực hiện bởi Nguyễn Duy Sơn - B23DCCN720_

**Bước 3: Chạy quy trình Model & Trực quan hóa chính**
Chạy file thực thi chính. File này sẽ lần lượt hiển thị các biểu đồ (bạn cần đóng cửa sổ biểu đồ để code tiếp tục chạy), train mô hình ML/DL, hiển thị bảng so sánh và cuối cùng mở giao diện dòng lệnh để bạn nhập thông tin thử nghiệm.

```bash
python DL01_sonnd.py
```

## 📊 Các mô hình được sử dụng

**Machine Learning:**

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

**Deep Learning:**

- Convolutional Neural Network (CNN - 1D)
- Recurrent Neural Network (RNN)
- Long Short-Term Memory (LSTM)

## 💡 Tương tác trực tiếp (Phần 2G)

Ở cuối phiên chạy của `DL01_sonnd.py`, hệ thống sẽ yêu cầu bạn nhập:

- Nghề nghiệp (vd: student, engineer, doctor,...)
- Tuổi
- Chiều cao (cm)
- Cân nặng (kg)

Sau đó, hệ thống sẽ tính toán BMI thực tế, đưa ra nhãn dự đoán từ mô hình học máy và hiển thị phác đồ lời khuyên dinh dưỡng/tập luyện tương ứng được lấy từ file `kb_healthGuide.json`.

## 📞 Liên hệ

Nếu bạn có bất kỳ thắc mắc hoặc góp ý nào về dự án, vui lòng liên hệ với tác giả qua email: **uchihason5@gmail.com**.
