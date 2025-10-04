# Real-time Multiplayer Rock-Paper-Scissors Game using AI

  <!--  demo  -->

## 📜 Giới thiệu

Đây là một dự án ứng dụng Trí tuệ Nhân tạo (AI) để xây dựng một trò chơi Oẳn-Tù-Tì (Kéo-Búa-Bao) có thể chơi được bởi nhiều người trong thời gian thực. Ứng dụng sử dụng camera từ điện thoại thông qua app IP Webcam, nhận diện cử chỉ tay của người chơi bằng MediaPipe, và xác định người thắng/thua dựa trên mô hình Machine Learning đã được huấn luyện.

Dự án này là một minh chứng thực tế về quy trình xây dựng một sản phẩm AI hoàn chỉnh: từ thu thập và xử lý dữ liệu, huấn luyện mô hình, cho đến triển khai một ứng dụng tương tác, tối ưu hóa hiệu năng.

### ✨ Các tính năng chính

-   **Nhận dạng Real-time**: Phân tích và nhận dạng cử chỉ tay trực tiếp từ luồng video.
-   **Hỗ trợ Nhiều người chơi**: Tự động phát hiện, theo dõi và gán ID cho nhiều người chơi trong khung hình.
-   **Bất biến với Góc xoay**: Nhận dạng chính xác cử chỉ tay dù cổ tay xoay ở bất kỳ góc độ nào.
-   **Logic Trò chơi "Odd Man Out"**: Tự động xác định người thắng/thua trong một nhóm dựa trên luật "người lẻ".
-   **Máy trạng thái (State Machine)**: Quản lý vòng chơi một cách tự động (Chờ, Sẵn sàng, Ra kéo, Kết quả).
-   **Tối ưu hóa cho CPU**: Áp dụng các kỹ thuật như Frame Skipping và Threading để đảm bảo ứng dụng chạy mượt mà trên nhiều cấu hình máy.

## 🛠️ Công nghệ sử dụng

-   **Ngôn ngữ**: Python 3.10+
-   **Thư viện Thị giác Máy tính**: OpenCV
-   **Nhận dạng Bàn tay**: Google MediaPipe
-   **Huấn luyện Mô hình**: Scikit-learn (sử dụng mô hình SVM)
-   **Xử lý Dữ liệu**: Pandas, NumPy
-   **Nguồn Video**: Ứng dụng IP Webcam (Android)

## 🚀 Hướng dẫn Cài đặt và Chạy dự án

Để chạy dự án này trên máy của bạn, hãy làm theo các bước sau:

### 1. Yêu cầu Cần thiết

-   Python 3.10 trở lên.
-   Một điện thoại Android đã cài đặt ứng dụng [IP Webcam](https://play.google.com/store/apps/details?id=com.pas.webcam).
-   Máy tính và điện thoại được kết nối vào cùng một mạng Wi-Fi.

### 2. Cài đặt Môi trường

**a. Clone repository này về máy:**
```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

**b. Tạo và kích hoạt môi trường ảo (khuyến khích):**
```bash
# Đối với Windows
python -m venv venv
.\venv\Scripts\activate

# Đối với macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

**c. Cài đặt các thư viện cần thiết:**
```bash
pip install -r requirements.txt
```
*(Nếu chưa có file `requirements.txt`, hãy tạo nó với nội dung sau):*
```txt
opencv-python
mediapipe
scikit-learn
pandas
joblib
numpy
tqdm
```

### 3. Chuẩn bị Dữ liệu và Huấn luyện Mô hình

**a. Tải Dataset:**
Tải và giải nén 2 bộ dữ liệu sau vào thư mục `tmp/` trong dự án:
-   **Train set**: [rps.zip](https://storage.googleapis.com/tensorflow-1-public/course2/week4/rps.zip)
-   **Test set**: [rps-test-set.zip](https://storage.googleapis.com/tensorflow-1-public/course2/week4/rps-test-set.zip)

Sau khi giải nén, cấu trúc thư mục của bạn sẽ trông như sau:
```
RPS_Project/
└── tmp/
    ├── rps-train/
    └── rps-test/
```

**b. Huấn luyện Mô hình:**
Chạy script sau từ thư mục gốc của dự án. Script này sẽ đọc dữ liệu ảnh, trích xuất landmarks, chuẩn hóa (bao gồm cả việc làm bất biến với góc xoay), huấn luyện mô hình SVM và lưu lại.
```bash
python src/train_rps_classifier_v3.py
```
Sau khi chạy xong, bạn sẽ có các file model trong thư mục `models/`.

### 4. Chạy Ứng dụng Chính

**a. Khởi động IP Webcam trên điện thoại:**
- Mở ứng dụng IP Webcam.
- Cuộn xuống dưới cùng và chọn "Start server".
- Màn hình sẽ hiển thị một địa chỉ IP, ví dụ `http://192.168.1.5:8080`.

**b. Cập nhật địa chỉ IP trong code:**
- Mở file `src/main_app_optimized.py`.
- Tìm đến dòng `CAM_URL` và thay đổi địa chỉ IP cho khớp với địa chỉ trên điện thoại của bạn.
```python
CAM_URL = "http://192.168.1.5:8080/video" # THAY ĐỔI IP CỦA BẠN VÀO ĐÂY
```

**c. Chạy ứng dụng:**
```bash
python src/main_app_optimized.py
```
Một cửa sổ sẽ hiện lên, hiển thị video từ camera của bạn. Hãy rủ bạn bè cùng chơi!

## 📂 Cấu trúc Dự án

```
RPS_Project/
├── data/                  # Chứa dataset landmarks đã được xử lý (tự động tạo)
├── models/                # Chứa model và encoder đã huấn luyện (tự động tạo)
├── src/
│   ├── train_rps_classifier_v3.py   # Script để huấn luyện model cuối cùng
│   └── main_app_optimized.py      # File ứng dụng chính, đã tối ưu hóa
├── tmp/                     # Chứa dataset ảnh gốc (cần tải về)
└── README.md                # File hướng dẫn này
```

## 🧠 Nguyên lý Hoạt động

1.  **Trích xuất Đặc trưng (Feature Extraction):** Thay vì dùng ảnh thô, dự án sử dụng MediaPipe để trích xuất 21 điểm landmarks (khớp xương) của bàn tay. Dữ liệu này nhẹ hơn và ít bị ảnh hưởng bởi nền, ánh sáng.
2.  **Chuẩn hóa Nâng cao (Advanced Normalization):**
    -   **Vị trí**: Tọa độ được dịch chuyển để cổ tay luôn ở gốc (0,0).
    -   **Kích thước**: Tọa độ được co giãn dựa trên kích thước thực tế của bàn tay.
    -   **Góc xoay**: Toàn bộ bộ xương bàn tay được "xoay ảo" về một hướng chuẩn (hướng lên trên) trước khi xử lý. Điều này giúp mô hình nhận diện đúng ngay cả khi tay bị lật ngược.
3.  **Mô hình Phân loại**: Một mô hình Support Vector Machine (SVM) được huấn luyện trên dữ liệu landmarks đã chuẩn hóa để phân loại 3 cử chỉ: Kéo, Búa, Bao.
4.  **Tracking & Game Logic**: Trong thời gian thực, ứng dụng theo dõi vị trí của các bàn tay để gán ID người chơi và áp dụng luật chơi "Odd Man Out" để xác định kết quả.

## 🤝 Đóng góp

Mọi sự đóng góp đều được chào đón! Nếu bạn có ý tưởng để cải thiện dự án, vui lòng tạo một `Pull Request` hoặc mở một `Issue`.

## 📄 Giấy phép

Dự án này được cấp phép theo Giấy phép MIT. Xem file `LICENSE` để biết thêm chi tiết.