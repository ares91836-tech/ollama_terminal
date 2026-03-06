# Ollama Terminal

一个可视化的Ollama操作终端应用程序，用于管理和控制本地Ollama服务。

## 功能特性

- 启动和停止Ollama服务
- 管理模型：查看、下载、删除模型
- 与模型交互：发送提示词并查看响应
- 对话历史记录管理
- 支持深色/浅色主题切换
- 响应式设计，适应不同屏幕尺寸

## 系统要求

- Python 3.8 或更高版本
- 已安装 Ollama
- 操作系统：Windows、macOS、Linux

## 安装步骤

1. **安装 Python**
   - 从 [Python 官网](https://www.python.org/downloads/) 下载并安装 Python 3.8 或更高版本
   - 确保在安装过程中勾选 "Add Python to PATH"

2. **安装依赖项**
   打开命令行终端，运行以下命令：

   ```bash
   pip install PyQt5 requests
   ```

3. **下载 Ollama**
   - 从 [Ollama 官网](https://ollama.com/) 下载并安装 Ollama
   - 安装完成后，Ollama 服务会自动启动

4. **运行应用程序**
   - 进入应用程序所在目录
   - 运行以下命令：

   ```bash
   python ollama_terminal.py
   ```

## 使用指南

### 服务管理
- **启动服务**：点击 "Start Service" 按钮启动 Ollama 服务
- **停止服务**：点击 "Stop Service" 按钮停止 Ollama 服务
- 服务状态会实时显示在顶部状态栏

### 模型管理
- **查看模型**：在 "Models" 标签页中查看已安装的模型
- **下载模型**：点击 "Pull Model" 按钮，输入模型名称（如 "llama2"）
- **删除模型**：选择模型后点击 "Delete Model" 按钮
- **刷新模型列表**：点击 "Refresh" 按钮更新模型列表

### 模型交互
1. 在 "Models" 标签页中选择一个模型
2. 在右侧输入框中输入提示词
3. 点击 "Send" 按钮或按 Enter 键发送
4. 模型响应会实时显示在聊天区域

### 历史记录
- **查看历史**：在 "History" 标签页中查看过去的对话
- **加载历史**：点击历史记录项加载到聊天区域
- **清除历史**：点击 "Clear" 按钮清除所有历史记录

### 设置
- 点击菜单栏中的 "File" -> "Settings"
- 配置 Ollama API URL（默认为 http://localhost:11434）
- 切换深色/浅色主题

## 常见问题

### Ollama 服务无法启动
- 确保 Ollama 已正确安装
- 检查系统是否有足够的内存
- 尝试以管理员权限运行应用程序

### 模型下载失败
- 确保网络连接正常
- 检查 Ollama 服务是否正在运行
- 尝试使用完整的模型名称（如 "llama2:latest"）

### 应用程序崩溃
- 确保已安装所有依赖项
- 检查 Python 版本是否为 3.8 或更高
- 尝试重启应用程序

## 技术支持

如果遇到问题，请检查以下事项：
- 确保 Ollama 服务正在运行
- 确保网络连接正常
- 检查 Python 依赖项是否正确安装

## 依赖项

- Python 3.8+
- PyQt5 - 用于构建 GUI 界面
- requests - 用于与 Ollama API 通信

## 许可证

本项目采用 MIT 许可证。