```
# YOLOv8 + InsightFace 实时人脸识别
YOLOv8 + InsightFace Real-time Face Recognition

> 点击下方标签切换语言｜Click the section to switch language
<details open>
<summary>🇨🇳 中文文档</summary>

## 项目简介
本项目是一套本地离线实时人脸识别程序，基于 **YOLOv8-Face** 做人脸检测，**InsightFace** 提取人脸特征向量，通过余弦相似度完成人脸比对识别。
- 全程离线运行，不需要联网
- 摄像头实时检测、识别、标注人脸
- 支持交互录入人脸，自动保存人脸特征库
- 隔帧推理策略，降低 CPU 负载，提升画面流畅度
- 人脸库分为总库 `face_db.json`，同时自动生成单人备份特征文件
- 自动过滤非法字符，防止保存文件名报错

## ✨ 功能清单
- [x] 摄像头实时人脸检测
- [x] 离线人脸特征提取与比对
- [x] 按键 `s` 录入画面中面积最大的人脸
- [x] 按键 `q` 退出程序
- [x] 余弦相似度匹配识别
- [x] 识别结果可视化绘制（框+名称）
- [x] 人脸库持久化 JSON 存储
- [x] 录入人脸单人特征备份
- [x] 文件名非法字符清洗

## 📁 项目目录结构
```

yolo-insightface-face-recognition/
├── main.py              # 主程序源代码
├── yolov8n-face.pt      # YOLOv8 人脸检测权重文件
├── face_db.json         # 全局人脸特征库（程序自动生成）
├── *.json               # 单人独立人脸备份文件（录入时自动生成）
└── README.md            # 项目说明文档

```

## 🧰 环境依赖
推荐 Python 版本：`3.8 ~ 3.11`
> 更高版本可能存在依赖兼容问题，请自行测试

```bash
pip install ultralytics opencv-python numpy insightface
```

## 📥 模型准备

1. 下载 `yolov8n-face.pt` 模型权重，放到项目根目录
可以在 YOLO-Face 相关仓库、Ultralytics 社区获取权重
2. InsightFace 在程序**第一次运行时**，会自动下载内置的人脸特征模型，缓存到本地，后续不再需要联网。

## ⚙️ 参数配置说明

在 `main.py` 文件最上方修改配置：

```
MODEL_PATH = "yolov8n-face.pt"
SKIP_FRAME = 2
THRESHOLD = 0.55
```

表格

| 参数 | 说明 |
| --- | --- |
| `MODEL_PATH` | YOLOv8 人脸检测模型路径 |
| `SKIP_FRAME` | 隔帧推理，每 N 帧执行一次检测识别；数值越大 CPU 占用越低，延迟越高 |
| `THRESHOLD` | 相似度阈值，范围 0~1；数值越大识别判定越严格，更容易识别为 unknown |

## 🚀 运行方式

```
python main.py
```

### 快捷键说明

表格

| 按键 | 功能 |
| --- | --- |
| `s` | 选取当前画面面积最大的人脸，录入人脸库，控制台输入姓名保存 |
| `q` | 关闭窗口，释放摄像头资源，退出程序 |

## 🎯 识别可视化规则

- **绿色矩形框 + 人名**：匹配到人脸库，识别成功
- **红色矩形框 + unknown**：未匹配到人脸库，未知人脸

## ❗ 常见问题与解决方案

1. **无法打开摄像头**
摄像头被其他程序占用，或者设备编号不对。修改 `cv2.VideoCapture(0)` 里面的编号，尝试 `1`、`2`。
2. **录入人脸时提示无法提取人脸特征**
   - 保证光线充足，不要逆光、暗光
   - 人脸正对摄像头，不侧脸、不低头、无口罩遮挡
   - 人脸在画面中不要过小，可以靠近摄像头
   - 可以调整 `face_app.prepare(ctx_id=0, det_size=(320, 320))` 的 det_size
3. **识别经常认错、识别不稳定**
   - 调整 `THRESHOLD` 阈值
   - 录入人脸时尽量使用正面、光线均匀的照片
   - 同一个人可以多次录入不同角度人脸提升鲁棒性
4. **CPU 占用很高，画面卡顿**
调大 `SKIP_FRAME`，减少推理频率；有 NVIDIA 显卡可以配置 GPU 推理加速。
5. **保存人脸文件报错**
代码内置 `sanitize_name` 自动过滤文件名非法字符，尽量不要输入特殊符号作为人名。

## ⚠️ 重要声明

- 当前代码默认使用 CPU 推理，没有开启 GPU；有显卡环境可以自行配置。
- 人脸库使用明文 JSON 存储，不适合高安全等级的生产场景。
- 本项目仅用于学习、科研用途。使用人脸识别技术请严格遵守国家法律法规，禁止未经授权的监控、身份核验等违规使用。

## 📌 后续可扩展方向

- 增加人脸库删除、查看、清空功能
- 支持本地图片、视频文件识别
- 支持 RTSP 网络摄像头视频流
- 增加识别日志保存
- 支持 GPU 加速推理
- 增加多线程优化提升帧率

</details><details>
<summary>🇬🇧 English Documentation</summary>## Project Introduction

This is an offline local real-time face recognition program. It uses **YOLOv8-Face** for face detection and **InsightFace** to extract face embedding features. Face matching is implemented by cosine similarity calculation.

- Fully offline operation, no internet connection required
- Real-time camera face detection, recognition and visualization
- Interactive face registration, automatically save face feature database
- Skip-frame inference strategy to reduce CPU load and improve frame smoothness
- Global face database `face_db.json`, and automatically generate independent backup file for each person
- Automatic filtering of illegal characters to avoid file saving errors

## ✨ Features

- Real-time camera face detection
- Offline face feature extraction and matching
- Press `s` to register the largest face in the frame
- Press `q` to exit the program
- Cosine similarity matching
- Visual drawing: bounding box + name label
- Persistent face database stored in JSON
- Individual face feature backup on registration
- Sanitize invalid filename characters

## 📁 Project Structure

```
yolo-insightface-face-recognition/
├── main.py              # Main source code
├── yolov8n-face.pt      # YOLOv8 face detection weight
├── face_db.json         # Global face feature database (auto-generated)
├── *.json               # Individual face backup files (auto-generated)
└── README.md            # Project documentation
```

## 🧰 Dependencies

Recommended Python version: `3.8 ~ 3.11`

> 
> Newer versions may have compatibility issues, test by yourself.

```
pip install ultralytics opencv-python numpy insightface
```

## 📥 Model Preparation

1. Download `yolov8n-face.pt` and place it in the project root directory.
You can get the weight from YOLO-Face repositories or Ultralytics community.
2. InsightFace will automatically download its built-in face model on the first run and cache it locally. No network needed afterwards.

## ⚙️ Configuration

Modify parameters at the top of `main.py`:

```
MODEL_PATH = "yolov8n-face.pt"
SKIP_FRAME = 2
THRESHOLD = 0.55
```

表格

| Parameter | Description |
| --- | --- |
| `MODEL_PATH` | Path of YOLOv8 face detection model |
| `SKIP_FRAME` | Run inference every N frames. Larger value reduces CPU usage but increases delay |
| `THRESHOLD` | Similarity threshold (0~1). Higher value means stricter matching, more likely to return unknown |

## 🚀 Run

```
python main.py
```

### Keyboard Shortcuts

表格

| Key | Action |
| --- | --- |
| `s` | Register the largest face in the current frame, input name in console |
| `q` | Close window, release camera and exit |

## 🎯 Visualization Rule

- **Green box + name**: Matched face, recognized successfully
- **Red box + unknown**: Not found in face database, unknown person

## ❗ Troubleshooting

1. **Cannot open camera**
Camera occupied by other software or wrong device index. Try changing `cv2.VideoCapture(0)` to `1`, `2`.
2. **Failed to extract embedding during registration**
   - Ensure good lighting, avoid backlight or dark environment
   - Face faces the camera, no side face, no mask or occlusion
   - Do not keep the face too small; move closer to camera
   - Adjust `det_size` in `face_app.prepare(...)`
3. **Incorrect or unstable recognition**
   - Tune `THRESHOLD`
   - Register clear frontal face with uniform lighting
   - Register multiple angles for one person to improve robustness
4. **High CPU usage and lag**
Increase `SKIP_FRAME` to reduce inference frequency. GPU acceleration is recommended if you have NVIDIA GPU.
5. **Error when saving face file**
The function `sanitize_name` filters invalid characters automatically. Avoid special symbols in names.

## ⚠️ Notice

- The code uses CPU inference by default. You can configure GPU acceleration manually.
- Face database is plain JSON, not suitable for high-security production scenarios.
- This project is for learning and research only. Please comply with local laws and regulations when using face recognition technology. Unauthorized surveillance or identity verification is prohibited.

## 📌 Future Improvements

- Add delete / view / clear functions for face database
- Support recognition for local images and video files
- Support RTSP IP camera stream
- Add recognition log
- Enable GPU inference acceleration
- Multi-thread optimization for higher FPS

</details>
