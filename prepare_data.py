import os
import requests
import zipfile
from tqdm import tqdm 

def download_and_unzip(url, zip_path, extract_path, description):
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    os.makedirs(extract_path, exist_ok=True)
    if not os.path.exists(zip_path):
        print(f"Đang tải {description}...")
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status() 
            total_size = int(response.headers.get('content-length', 0))
            
            with open(zip_path, 'wb') as f, tqdm(
                desc=zip_path,
                total=total_size,
                unit='iB',
                unit_scale=True,
                unit_divisor=1024,
            ) as bar:
                for chunk in response.iter_content(chunk_size=8192):
                    size = f.write(chunk)
                    bar.update(size)
            print(f"Đã tải xong: {zip_path}")
        except requests.exceptions.RequestException as e:
            print(f"Lỗi khi tải file: {e}")
            return
    else:
        print(f"File {zip_path} đã tồn tại, bỏ qua bước tải.")
    print(f"Đang giải nén {zip_path} vào {extract_path}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        print("Giải nén hoàn tất.")
    except zipfile.BadZipFile:
        print(f"Lỗi: File {zip_path} không phải là file zip hợp lệ hoặc đã bị hỏng.")
    except Exception as e:
        print(f"Lỗi không xác định khi giải nén: {e}")

if __name__ == "__main__":
    train_url = 'https://storage.googleapis.com/tensorflow-1-public/course2/week4/rps.zip'
    test_url = 'https://storage.googleapis.com/tensorflow-1-public/course2/week4/rps-test-set.zip'
    train_zip_path = 'tmp/rps.zip'
    test_zip_path = 'tmp/rps-test-set.zip'
    train_extract_path = 'tmp/rps-train'
    test_extract_path = 'tmp/rps-test'
    download_and_unzip(train_url, train_zip_path, train_extract_path, "bộ dữ liệu training")
    print("-" * 20)
    download_and_unzip(test_url, test_zip_path, test_extract_path, "bộ dữ liệu testing")