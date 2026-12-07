# BẢN AI ROI: KẾT HỢP NỀN THÍCH NGHI VÀ NHẬN DIỆN NGƯỜI

Xem `HUONG_DAN_AI_ROI.txt` để tải mô hình YOLOv8n ONNX, chạy setup và hiệu chỉnh.
**Bắt buộc cài thêm mô hình AI ~12.8 MB qua setup_windows.bat hoặc cai_ai_model_windows.bat. Model không nằm trong ZIP.**
**AUTO chỉ hoạt động khi có mô hình và dữ liệu AI từ camera, tránh bật toàn bộ đèn do thay đổi ánh sáng.**

# SMART LIGHT ICTU — ESP32-S3 + camera + 6 PWM + LCD 16x2 I2C

**Phiên bản cập nhật từ dashboard ICTU xanh–trắng:** giữ nguyên Chatbox tiếng Việt, nhận diện giọng nói, chỉ phản hồi sau khi thực hiện PWM và nhận ACK, camera/ROI, AUTO/MANUAL, biểu đồ PWM, ba thư mục ảnh tùy ý. Thêm **LCD1602 I2C chạy trên GPIO47 (SDA) và GPIO21 (SCL)**.

## 1. Điều kiện phần cứng trước khi nạp

**QUAN TRỌNG:** Trên **ESP32-S3-EYE chính hãng**, GPIO47 và GPIO21 vốn nối vào màn hình **SPI 1,3 inch** trên bo phụ (`LCD_SDA`/`LCD_SCLK`; đây là **SPI, không phải I2C**). **Phải tháo hoặc ngắt hẳn bo/màn SPI nguyên bản trước khi dùng hai GPIO này làm I2C**. Nếu giữ màn SPI 1,3 inch, *không dùng firmware LCD1602 với cặp chân này* vì sẽ xung đột phần cứng. Xem sơ đồ gốc của Espressif: https://dl.espressif.com/dl/schematics/SCH_ESP32-S3-EYE_SUB_V1.1_20210913.pdf

**LCD phải là loại 16x2 HD44780 gắn module mở rộng I2C PCF8574**, thường có 4 chân `GND VCC SDA SCL` và biến trở chỉnh tương phản. Chân như sau:

| LCD I2C | ESP32-S3-EYE | Ghi chú |
|---|---|---|
| SDA | GPIO47 | Tháo/ngắt màn SPI nguyên bản |
| SCL | GPIO21 | Tháo/ngắt màn SPI nguyên bản |
| GND | GND | Chung mass |
| VCC | Nguồn theo đúng module | Nhiều backpack dùng **5 V** |

**Không đưa tín hiệu SDA/SCL 5 V trực tiếp vào ESP32-S3 (GPIO 3,3 V).** Khi backpack PCF8574 cấp 5 V và kéo lên 5 V, cần **bộ chuyển mức I2C hai chiều 3,3 ↔ 5 V**: LV nối phía ESP32, HV nối phía LCD. Nếu có module LCD hoàn toàn hoạt động với 3,3 V và điện trở pull-up lên 3,3 V, có thể nối trực tiếp sau khi kiểm tra datasheet thực tế. Đừng nhầm module I2C với LCD 16 chân song song không có backpack.

I2C tự dò các địa chỉ PCF8574 `0x20` đến `0x27`, PCF8574A `0x38` đến `0x3F` (gồm `0x27`/`0x3F`). Driver hỗ trợ cách nối PCF8574 thông dụng `P0=RS`, `P1=RW`, `P2=E`, `P3=backlight`, `P4..P7=D4..D7`. Backpack dùng mapping khác cần chỉnh `lcd1602_i2c.h`. **Không cần cài thư viện LiquidCrystal_I2C**; firmware sử dụng `Wire.h` có sẵn trong Arduino core.

### Sáu vùng LED giữ nguyên

| Vùng | LED | GPIO PWM |
|---|---:|---:|
| V1 · Cuối lớp | 0 | 1 |
| V2 · Dãy bàn trái | 1 | 42 |
| V3 · Dãy bàn giữa | 2 | 41 |
| V4 · Dãy bàn phải | 3 | 39 |
| V5 · Máy chiếu | 4 | 40 |
| V6 · Bục giảng | 5 | 2 |

Chân camera OV3660 và khung ROI giữ nguyên theo firmware cũ. LED phải được điều khiển qua mạch driver phù hợp, không lấy công suất tải lớn trực tiếp từ GPIO.

## Kịch bản chiếu sáng

Chọn một kịch bản trên dashboard để đặt mức PWM cho các vùng. Ở **AUTO**, mức sáng được áp dụng cho vùng đang được AI nhận diện; ở **MANUAL**, preset áp dụng cho cả sáu vùng.

| Kịch bản | V1 | V2 | V3 | V4 | V5 | V6 |
|---|---:|---:|---:|---:|---:|---:|
| Học bình thường | 70% | 85% | 85% | 85% | 65% | 80% |
| Trình chiếu slide | 35% | 30% | 30% | 30% | 10% | 45% |
| Thuyết trình | 55% | 60% | 60% | 60% | 50% | 90% |
| Thi kiểm tra | 100% | 100% | 100% | 100% | 100% | 100% |

## 2. Nội dung LCD đã chọn

Tất cả hiển thị **không dấu, tối đa 16 ký tự/dòng**, tránh lỗi bảng mã LCD thông dụng.

**Trang tổng quan (tự đổi 4 giây):**

```text
ICTU SMART LIGHT
MANUAL LED: 3/6
```

Nếu AUTO, màn hiển thị `AUTO LED: 3/6`. Số `3/6` được tính từ 6 PWM thật mà firmware đã nhận và đặt thành công.

**Trang cảm biến (luân phiên với tổng quan):**

```text
ROI:2/6 CAM:OK
FPS:10 PC:OK
```

ROI/FPS là dữ liệu Python truyền sang khoảng 4 giây một lần (giá trị chỉ là ví dụ). `PC:OFF` nếu không có thông tin từ Python quá khoảng 15 giây. Nếu camera lỗi: `CAM:ERR`. Phần trăm LED không dựa vào giá trị giả lập.

**Khi bật 2 hoặc 3 vùng cùng một mức sáng:**

```text
BAT 3 VUNG: 50%
CUOI TRAI GIUA
```

Nếu tắt, dòng đầu đổi thành `TAT 3 VUNG`. Với danh sách vùng quá dài cho 16 ký tự, dòng hai tự thay thành mã `LED0,LED1,...` để không mất thông tin các đèn. Thông báo này duy trì **6 giây**, rồi về trang tổng quan.

**Nếu mức sáng khác nhau:** màn hình luân phiên **2 giây/trang**, mỗi trang hai vùng. Ví dụ sau khi dùng sáu thanh trượt PWM trong giao diện để đặt cuối lớp 50%, trái 70%, giữa 30%:

```text
CUOI LOP: 50%
BEN TRAI: 70%
```

rồi

```text
GIUA LOP: 30%
3 VUNG DA SET
```

Lưu ý: Chatbox hiện chỉ nhận **một mức % chung trong mỗi câu lệnh**. Muốn đặt các vùng **khác nhau** trong một lượt, hãy dùng các thanh PWM và bấm `ÁP DỤNG PWM`, hoặc gửi các lệnh chat riêng.

**Ưu tiên:** Sự kiện điều khiển (6 giây) > Tổng quan/ROI luân phiên (4 giây). AUTO chỉ cập nhật trạng thái mà không hiện sự kiện mỗi frame. Lệnh chat/giọng nói, preset, ALL OFF và PWM thủ công phát sự kiện LCD. Khi thiết bị mất LCD, chức năng PWM/camera vẫn chạy.

## 3. Firmware mới và cách nạp Arduino IDE

Mở **`firmware/SmartLight_ESP32/SmartLight_ESP32.ino`**. Giữ file **`lcd1602_i2c.h`** trong **cùng thư mục** khi nạp Arduino IDE; firmware đã `#include` header này.

- Arduino board package **Espressif Arduino-ESP32 core 3.3.12** (code dùng LEDC API của core 3.x).
- Chọn **ESP32S3 Dev Module** nếu bạn dùng board ESP32-S3 N16R8 đã cấu hình ở bản cũ. Chọn **Flash 16 MB**, **PSRAM OPI** theo đúng thông số module thực tế. S3-EYE chính hãng có thể dùng cấu hình bộ nhớ khác; kiểm tra phiên bản bo trước khi chọn.
- Với USB-to-UART **CH340/CP210x**: `USB CDC On Boot = Disabled`; tốc độ upload (Upload Speed) có thể là **115200**; tốc độ UART *khi chạy* là **921600 baud**. Đóng Serial Monitor trước khi kết nối Flask.
- UART0 của ESP32-S3 thường sử dụng `GPIO43 (TX)` và `GPIO44 (RX)`: TX của USB-to-UART nối RX của ESP32, RX nối TX, GND nối GND. Cần adapter tín hiệu **3,3 V TTL**, không đấu trực tiếp UART 5 V vào GPIO.
- Nếu bạn dùng màn SPI 1,3 inch gốc hoặc LCD backpack không tương thích pin map, **không nạp/cấp nguồn ngay** trước khi kiểm tra lại đấu dây.

Sau khi kết nối Flask, bấm `TEST PING`. Chuỗi PONG có `LCD=1` khi driver phát hiện thiết bị I2C, `LCD=0` khi không thấy. Cổng web hiển thị thêm mục **LCD 16x2 I2C: ĐÃ NHẬN LCD / KHÔNG THẤY LCD**. `LCD=1` chỉ xác nhận có thiết bị I2C tại địa chỉ đã dò, không chứng minh đã đọc được chữ trên LCD; nếu đèn nền sáng nhưng không thấy chữ, thử chỉnh biến trở tương phản trên backpack.

## 4. Chạy giao diện Windows

1. Giải nén ZIP đầy đủ (không chạy trực tiếp trong ZIP).
2. Chạy **`setup_windows.bat`** lần đầu để tạo `.venv`, cài các gói Python, tải YOLOv8n và mô hình Vosk tiếng Việt ngoại tuyến (~32 MB).
3. Chạy **`start_windows.bat`**, truy cập **http://127.0.0.1:5000** bằng Chrome/Edge.
4. Quét COM, chọn đúng cổng CH340/CP210x, baud **921600**, bấm **KẾT NỐI** và **TEST PING**.
5. Mở Chatbox, nhấn micro rồi nói lệnh; nhận dạng tiếng Việt chạy ngoại tuyến trên máy tính, không cần dịch vụ nhận dạng giọng nói của Chrome/Edge. Thu âm ưu tiên 16 kHz, bật tự cân bằng âm lượng và lọc tiếng trầm; Vosk xét nhiều giả thuyết, ưu tiên câu phân tích được thành lệnh hợp lệ. Có thể dừng một giây để gửi bản ghi hoặc nhấn nút micro lần nữa để kết thúc. Ví dụ: `Bật đèn vùng cuối lớp 50%`. ESP32 đặt PWM, nhận ACK rồi trợ lý xác nhận bằng văn bản/giọng nói. **Không báo thành công nếu ESP32 chưa ACK.**
6. Nếu muốn ba mức sáng khác nhau, kéo thanh tương ứng và nhấn **ÁP DỤNG PWM** (gửi **một lệnh BATCH** thay vì sáu lệnh liên tiếp). LCD sẽ luân phiên 2 giây/trang.

## 5. Giữ sẵn ba thư mục ảnh, tên file tùy ý

```text
static/custom/
├─ logo/             (đặt 1 ảnh PNG/JPG/JPEG tên bất kỳ)
├─ anh_sinh_vien/    (đặt 1 ảnh PNG/JPG/JPEG tên bất kỳ)
└─ id_sinh_vien/     (đặt 1 ảnh PNG/JPG/JPEG tên bất kỳ)
```

Không cần đổi tên file; cập nhật trang bằng `Ctrl + F5`.

## 6. Giao thức ESP32 được mở rộng nhưng vẫn tương thích cũ

| PC gửi | ESP32 trả | Tác dụng |
|---|---|---|
| `P` | `S3PONG,...,LCD=1/0` | Kiểm tra kết nối, camera, LCD |
| `F` | `S3JF` + JPEG | Nhận frame camera |
| `LED,id,pwm\n` | `S3ACK,LED,id,pwm` | Đặt một PWM |
| `BATCH,p0,...,p5\n` | `S3ACK,BATCH,OK` | Đặt đồng bộ 6 PWM |
| `INFO,AUTO,2,10\n` | `S3ACK,INFO,OK` | Cập nhật chế độ, ROI, FPS LCD |
| `EVT,7\n` | `S3ACK,EVT,OK` | Thông báo LCD cho LED 0,1,2 sau ACK PWM |
| `R` | `S3RECOVER,...` | Phục hồi camera |

**Điều khiển PWM và lời nói:** `/chat` gửi `BATCH` rồi đợi ACK mới gửi `EVT`; thông báo LCD không quyết định thành/bại điều khiển PWM. Trợ lý chỉ xác nhận thao tác sau ACK PWM; lỗi PWM không đọc thành công. Telemetry `INFO` được đồng bộ khóa UART, tránh xen lẫn dữ liệu JPEG.

## 7. Kiểm tra và giới hạn

Đã kiểm tra cú pháp Python/JS, các bài kiểm thử parser & dashboard, thứ tự TTS và cú pháp C++ bằng bộ header Arduino **mô phỏng**. **Chưa biên dịch trên core Arduino thật và chưa đo kiểm trực tiếp với ESP32-S3-EYE, LCD và LED thực tế**. Phải đối chiếu chân cắm, nguồn 3,3/5 V, khả năng giải phóng GPIO47/21 và thử riêng LCD trước khi ghép tải LED thật.

Nếu báo `LCD=0` hoặc LCD sáng đèn nền nhưng không có chữ: kiểm tra loại backpack, chân SDA/SCL, mức áp, biến trở tương phản, địa chỉ, cách nối PCF8574 và việc tháo màn SPI gốc.
