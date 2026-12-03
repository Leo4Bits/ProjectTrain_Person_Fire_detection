# Phát hiện lửa và người bằng YOLO11l cho robot chữa cháy tự hành

Repo này chứa notebook huấn luyện, fine-tune và đánh giá mô hình **YOLO11l** phát hiện hai lớp **lửa (`fire`)** và **người (`person`)**. Đây là mô-đun thị giác của đề tài *"Robot mini tự hành hỗ trợ chữa cháy"* (ROS 2 trên Raspberry Pi + ESP32-S3, nhận diện chạy ở trạm mặt đất).

## Nội dung

- Huấn luyện YOLO11l từ trọng số COCO trên khoảng 46,6 nghìn ảnh (lửa + người).
- Fine-tune thích nghi với camera thực địa của robot bằng **replay data**, để mô hình học thêm cảnh mới mà không quên lớp người.
- Đánh giá theo từng lớp trên tập test chung và trên tập test thu từ camera thực địa.

## Kết quả

Đo bằng `model.val(split="test")` (Ultralytics 8.4.192, ảnh 640×640, GPU Tesla T4).

**Tập test chung** (4.657 ảnh, 11.192 đối tượng: 2.251 lửa, 8.941 người)

| Mô hình | Lớp | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| Gốc (huấn luyện trên ~47k ảnh) | Tổng | 0,723 | 0,566 | 0,631 | 0,320 |
| | Lửa | 0,773 | 0,668 | 0,724 | 0,371 |
| | Người | 0,673 | 0,464 | 0,538 | 0,270 |
| Fine-tune + replay | Tổng | 0,710 | 0,560 | 0,624 | 0,333 |
| | Lửa | 0,771 | 0,650 | 0,712 | 0,385 |
| | Người | 0,649 | 0,469 | 0,536 | 0,282 |

Sau fine-tune, mAP@0.5 giảm nhẹ (lửa −1,2 điểm, người −0,2 điểm) còn mAP@0.5:0.95 tăng (lửa +1,4, người +1,2), tức mô hình giữ được năng lực cũ.

**Tập test camera thực địa** (430 ảnh, 425 đối tượng lửa; tập này chỉ gán nhãn lửa)

| Mô hình | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| Fine-tune + replay | 0,815 | 0,826 | 0,888 | 0,553 |

Mô hình gốc chưa được đo trên tập này nên chưa có số so sánh trực tiếp.

## Dữ liệu

Ảnh và nhãn **không** nằm trong repo. Tải từ Roboflow bằng tài khoản của bạn (xem mục *Cài đặt*).

| Tập | Train | Valid | Test | Lớp |
|---|---|---|---|---|
| Dữ liệu chung (lửa + người) | 32.605 | 9.316 | 4.657 | `fire`, `person` |
| Dữ liệu camera thực địa | 3.008 | 859 | 430 | chỉ `fire` |

Nguồn dữ liệu Roboflow dùng trong notebook:

| Dữ liệu | Roboflow (workspace/project) | Phiên bản |
|---|---|---|
| Người | `tran-nhat-nam-ujgvj/person-person-person-9vbak-j70rz` | 1 |
| Lửa và khói | `middle-east-tech-university/fire-and-smoke-detection-hiwia` | 2 |
| Gộp người + lửa + khói | `tran-nhat-nam-ujgvj/person-fire-smoke-40kimgplus` | 4 |

Quy ước lớp của mô hình cuối: `0 = fire`, `1 = person`. Một số tập gốc dùng thứ tự khác nên notebook có bước đổi chỉ số lớp; cần kiểm tra `model.names` và `data.yaml` khớp nhau trước khi train.

Trước khi công khai repo, hãy kiểm tra giấy phép của từng bộ dữ liệu.

## Quy trình huấn luyện

1. **Chuẩn bị dữ liệu:** tải từ Roboflow, đổi tên file, thống nhất chỉ số lớp.
2. **Huấn luyện mô hình gốc:** `yolo11l.pt`, 100 epoch, ảnh 640, batch 8, AMP, `cos_lr`, `lr0=0.01`, tăng cường dữ liệu mosaic, mixup, copy-paste, HSV (giữ độ sáng và màu lửa).
3. **Tiếp tục fine-tune** từ checkpoint tốt nhất (epoch 31, mAP 0,621) với `lr0=0.001`, không warmup.
4. **Fine-tune thích nghi camera thực địa (mini-replay):** trộn dữ liệu mới với một phần dữ liệu cũ.

Cấu hình bước 4:

| Thành phần | Giá trị |
|---|---|
| Trọng số khởi tạo | mô hình gốc (`best.pt`) |
| Dữ liệu train | 3.008 ảnh camera thực địa + 4.500 ảnh replay lấy ngẫu nhiên từ tập chung (3.000 ảnh có người, 1.500 ảnh còn lại) |
| Dữ liệu val | 500 ảnh ngẫu nhiên từ `valid` của tập chung |
| Lớp | `nc=2`, `names: {0: fire, 1: person}` |
| Siêu tham số | 15 epoch, batch 16, AdamW, `lr0=0.0001`, `lrf=0.1`, `cos_lr`, `warmup_epochs=2`, `freeze=10` (đóng băng backbone), `close_mosaic=3`, `patience=5`, AMP |

Log đầu khi train phải có dòng `Transferred 1015/1015 items from pretrained weights`, nghĩa là toàn bộ trọng số, kể cả lớp phân loại, được nạp lại.

## Bài học: fine-tune bằng dữ liệu thiếu một lớp

Lần fine-tune đầu chỉ dùng ảnh lửa (không có người). Kết quả trên tập test chung:

| Lớp | mAP@0.5 gốc | mAP@0.5 sau fine-tune chỉ ảnh lửa |
|---|---|---|
| Lửa | 0,724 | 0,442 |
| Người | 0,538 | 0,149 (Recall 0,464 → 0,034) |

Nguyên nhân chính: không có ví dụ dương nào của lớp `person` trong dữ liệu fine-tune nên mô hình học rằng người không bao giờ xuất hiện (catastrophic forgetting). Những điều rút ra:

- Dữ liệu fine-tune phải chứa ví dụ của **mọi lớp** cần giữ; replay một phần dữ liệu cũ là cách rẻ nhất.
- `nc` và `names` trong `data.yaml` phải khớp mô hình cũ. Nếu để `nc=1`, lớp phân loại cuối bị khởi tạo lại và mất kiến thức cũ.
- Dùng `lr0` nhỏ, ít epoch và `freeze` để hạn chế trôi trọng số.
- Đánh giá cả tập chung lẫn tập thực địa, vì chỉ nhìn một tập sẽ không thấy mô hình đang được hay mất.

## Cài đặt và chạy lại

```bash
pip install ultralytics roboflow
export ROBOFLOW_API_KEY="<key của bạn>"   # không ghi key trực tiếp trong notebook
export WANDB_API_KEY="<key của bạn>"      # chỉ cần nếu dùng Weights & Biases
```

Notebook được viết cho **Kaggle** (đường dẫn `/kaggle/input/...`, `/kaggle/working/...`); khi chạy ở máy khác, hãy sửa lại các đường dẫn này.

Tải dữ liệu:

```python
import os
from roboflow import Roboflow

rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
project = rf.workspace("tran-nhat-nam-ujgvj").project("person-fire-smoke-40kimgplus")
dataset = project.version(4).download("yolov11")
```

Fine-tune với replay:

```python
from ultralytics import YOLO

model = YOLO("best.pt")   # mô hình gốc
model.train(
    data="mix.yaml",      # train: [thư mục ảnh mới, replay.txt]; nc=2
    epochs=15, imgsz=640, batch=16,
    optimizer="AdamW", lr0=0.0001, lrf=0.1, cos_lr=True,
    warmup_epochs=2, freeze=10, close_mosaic=3, patience=5,
    cache=True, amp=True, save_period=1,
)
```

Đánh giá:

```python
from ultralytics import YOLO

metrics = YOLO("best.pt").val(data="data.yaml", split="test", imgsz=640, conf=0.001)
print(metrics.box.map50, metrics.box.map)
```

Suy luận:

```python
from ultralytics import YOLO

results = YOLO("best.pt").predict(source="video.mp4", conf=0.25, save=True)
```

## Cấu trúc repo

```
.
├── README.md
├── .gitignore
└── person-smoke-fire.ipynb   # toàn bộ pipeline: dữ liệu, huấn luyện, fine-tune, đánh giá
```

File trọng số (`*.pt`, khoảng 49 MB) không đưa vào repo; nên đăng ở mục *Releases* của GitHub.

## Hạn chế

- Tập camera thực địa nhỏ (430 ảnh), chỉ có nhãn lửa và có thể cùng nguồn video với dữ liệu fine-tune, nên kết quả trên tập này cần kiểm chứng thêm bằng các phiên quay độc lập.
- Tập val 500 ảnh dùng để chọn checkpoint có 48 tên khung trùng với tập train, nên điểm trên tập val này có thể hơi lạc quan. Các số liệu ở mục *Kết quả* lấy từ tập test.
- Lớp người còn yếu hơn lớp lửa (Recall khoảng 0,47).
- Notebook là nhật ký thực nghiệm, gồm cả các ô thử nghiệm cũ, nên một số ô phụ thuộc đường dẫn và thứ tự chạy trên Kaggle.

## Tác giả và giấy phép

- Nhóm thực hiện: *[điền tên tác giả / nhóm]*
- Giấy phép: *[chọn giấy phép]*. Lưu ý thư viện Ultralytics dùng giấy phép AGPL-3.0 (hoặc giấy phép doanh nghiệp), cần cân nhắc khi chọn giấy phép cho mã nguồn.
