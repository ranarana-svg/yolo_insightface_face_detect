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
