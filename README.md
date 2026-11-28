# OptiLab

OptiLab 是一个光学像质分析与学习平台，提供图像测评、结果报告和像质知识学习中心。

使用图文说明可参阅 [OptiLab 图解使用指南](OptiLab_图解使用指南.pdf)。

## 页面展示

**像质测评首页**

![像质测评首页](screenshots/home.png)

**像质学习中心**

![像质学习中心](screenshots/learning.png)

## 功能

- 分析色彩、白平衡、畸变、清晰度（SFR/MTF）和阶梯灰度，支持棋盘格相机标定。
- 通过对话描述测量需求，自动选择工具；也可在高级工具中手动指定参数和分析区域。
- 查看测量结果、图表和报告；材料不足时可补充后继续任务。
- 在像质学习中心查阅六个测量模块、关键名词、教学图解和新手教程。

## 安装与启动

建议使用 Python 3.10—3.12。先克隆仓库并进入目录：

```bash
git clone https://github.com/xiaomaijiangxie/optilab.git
cd optilab
python -m venv .venv
```

在 Windows PowerShell 中安装依赖并启动：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py
```

在 macOS 或 Linux 中：

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python server.py
```

启动后访问 [http://127.0.0.1:5000](http://127.0.0.1:5000)，学习中心可直接访问 [http://127.0.0.1:5000/learn](http://127.0.0.1:5000/learn)。首次安装依赖可能需要一些时间和磁盘空间。

## 使用方法

1. 在首页上传待分析图片，输入希望测量的内容。
2. 按需打开高级工具，选择自动或手动模式，调整参数或框选分析区域。
3. 启动任务并查看进度；如提示材料不足，补充所需图片后继续。
4. 查看测量结果与报告，或进入学习中心了解相关概念。

上传图片和生成的结果保存在 `output/`，该目录由程序自动创建。任务状态保存在内存中，服务重启后需新建任务；已有报告和结果文件仍保存在输出目录。

## 可选：配置在线模型

在线模型需要自行申请并配置 API，仓库不提供 API 密钥：

- **LLM（文本大模型）**：用于理解文本需求、教学问答及生成报告。模板中的 `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL` 和 `DEEPSEEK_MODEL` 分别填写密钥、服务地址和模型名。
- **VLM（视觉语言模型）**：用于需要在线视觉理解的功能。模板中的 `ALIYUN_COMPAT_VLM_API_KEY`、`ALIYUN_COMPAT_VLM_BASE_URL` 和 `ALIYUN_COMPAT_VLM_MODEL` 分别填写密钥、兼容接口地址和模型名。

未配置 API 时，仍可使用本地分析工具、本地意图识别、知识卡片和教程；教学问答及报告可使用本地回退。将 `.env.example` 复制为 `.env`，按所用服务填写配置，然后重启服务：

```powershell
Copy-Item .env.example .env
```

macOS 或 Linux 可使用 `cp .env.example .env`。请勿提交 `.env` 或将密钥公开；仓库中的模板不包含密钥。

## 项目结构

```text
dashboard/    页面、样式、脚本与教学图解
src/agent/    意图识别、任务编排、模型配置与知识检索
src/auto_roi/ 分析区域检测
src/modules/  各项像质分析与标定模块
src/report/   报告生成
knowledge/    运行时知识库
models/       本地意图模型
server.py     Web 服务入口
```

当前服务适合本地使用，尚未针对正式公网部署进行配置。测量结果应结合样图质量、测量条件和实际场景解释；学习中心的图解用于教学示意。
