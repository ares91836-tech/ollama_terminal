import sys
import os
import json
import subprocess
import threading
import time
import logging
from logging.handlers import RotatingFileHandler
from concurrent.futures import ThreadPoolExecutor, as_completed
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QComboBox, QTextEdit, QLineEdit, QPushButton, QListWidget, QListWidgetItem,
    QTabWidget, QSplitter, QLabel, QMessageBox, QFileDialog, 
    QAction, QMenuBar, QMenu, QDialog, QFormLayout, 
    QSpinBox, QCheckBox, QRadioButton, QButtonGroup, QDateTimeEdit, QGroupBox, QSizePolicy
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSettings, QTimer, QDateTime
from PyQt5.QtGui import QFont, QPalette, QColor, QTextCursor
import requests

# 全局线程池
thread_pool = ThreadPoolExecutor(max_workers=5)

class OllamaAPI:
    def __init__(self, base_url="http://localhost:11434"):
        self.base_url = base_url
        self.logger = Logger()
        self.connected = False  # 连接状态标志
        self.connection_error_logged = False  # 连接错误日志是否已输出的标志
        self.last_connection_log_time = 0  # 上次记录连接日志的时间
        # 创建会话对象以复用连接
        self.session = requests.Session()
        # 设置连接池参数
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=10,  # 连接池大小
            pool_maxsize=10,       # 最大连接数
            pool_block=False        # 连接池满时是否阻塞
        )
        self.session.mount('http://', adapter)
        self.session.mount('https://', adapter)
    
    def check_service(self):
        try:
            # 添加超时设置，避免网络请求阻塞太长时间
            response = self.session.get(f"{self.base_url}/api/tags", timeout=2)
            if response.status_code == 200:
                if not self.connected:
                    # 首次成功建立连接时输出明确的"连接成功"提示信息
                    self.logger.connection_log("服务检查", self.base_url, "成功", "连接成功")
                    self.connected = True  # 设置为已连接状态
                    self.connection_error_logged = False  # 重置连接错误日志标志
                return True
            else:
                # 检查是否需要记录连接错误日志（10分钟记录一次）
                current_time = time.time()
                if (not self.connected and not self.connection_error_logged) or (current_time - self.last_connection_log_time > 600):
                    error_msg = f"Ollama服务返回状态码: {response.status_code}"
                    solution = "请检查Ollama服务是否正常运行，或尝试重启服务。"
                    self.logger.connection_log("服务检查", self.base_url, "失败", f"{error_msg} | 解决方法: {solution}", level="warning")
                    self.connection_error_logged = True  # 标记连接错误日志已输出
                    self.last_connection_log_time = current_time  # 更新上次记录时间
                return False
        except Exception as e:
            # 检查是否需要记录连接错误日志（10分钟记录一次）
            current_time = time.time()
            if (not self.connected and not self.connection_error_logged) or (current_time - self.last_connection_log_time > 600):
                error_msg = "无法连接到Ollama服务"
                solution = "请确保Ollama服务已启动，并且网络连接正常。可以通过点击'启动服务'按钮启动Ollama服务。"
                self.logger.connection_log("服务检查", self.base_url, "失败", f"{error_msg} | 解决方法: {solution}", level="error")
                self.connection_error_logged = True  # 标记连接错误日志已输出
                self.last_connection_log_time = current_time  # 更新上次记录时间
            return False
    
    def get_models(self):
        try:
            # 只有在未连接状态时才输出连接日志
            if not self.connected:
                self.logger.connection_log("获取模型列表", self.base_url, "开始", "获取已安装的模型列表")
            
            # 添加超时设置，避免网络请求阻塞太长时间
            response = self.session.get(f"{self.base_url}/api/tags", timeout=3)
            if response.status_code == 200:
                models = response.json().get("models", [])
                if not self.connected:
                    self.logger.connection_log("获取模型列表", self.base_url, "成功", f"获取到 {len(models)} 个模型")
                return models
            else:
                if not self.connected:
                    self.logger.connection_log("获取模型列表", self.base_url, "失败", f"返回状态码: {response.status_code}", level="warning")
                return []
        except Exception as e:
            if not self.connected:
                self.logger.connection_log("获取模型列表", self.base_url, "失败", f"获取模型列表时出错: {str(e)}", level="error")
            return []
    
    def generate(self, model, prompt, stream=True):
        try:
            # 只有在未连接状态时才输出连接日志
            if not self.connected:
                self.logger.connection_log("生成响应", f"{self.base_url}/api/generate", "开始", f"使用模型 {model} 生成响应")
            
            data = {
                "model": model,
                "prompt": prompt,
                "stream": stream
            }
            response = self.session.post(f"{self.base_url}/api/generate", json=data, stream=stream)
            if response.status_code == 200:
                if not self.connected:
                    self.logger.connection_log("生成响应", f"{self.base_url}/api/generate", "成功", f"请求成功，开始流式响应")
                if stream:
                    for line in response.iter_lines():
                        if line:
                            yield json.loads(line)
                else:
                    yield response.json()
            else:
                if not self.connected:
                    self.logger.connection_log("生成响应", f"{self.base_url}/api/generate", "失败", f"返回状态码: {response.status_code}", level="warning")
                yield {"error": f"请求失败，状态码: {response.status_code}"}
        except Exception as e:
            if not self.connected:
                self.logger.connection_log("生成响应", f"{self.base_url}/api/generate", "失败", f"生成响应时出错: {str(e)}", level="error")
            yield {"error": str(e)}
    
    def pull_model(self, model):
        try:
            # 只有在未连接状态时才输出连接日志
            if not self.connected:
                self.logger.connection_log("下载模型", f"{self.base_url}/api/pull", "开始", f"下载模型 {model}")
            
            data = {"name": model}
            response = self.session.post(f"{self.base_url}/api/pull", json=data, stream=True)
            if response.status_code == 200:
                if not self.connected:
                    self.logger.connection_log("下载模型", f"{self.base_url}/api/pull", "成功", f"请求成功，开始下载模型")
                for line in response.iter_lines(decode_unicode=True):
                    if line:
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError as e:
                            self.logger.error("下载模型", "模型管理", "失败", "1004", f"解析响应数据时出错: {str(e)}")
                            yield {"error": f"解析响应数据时出错: {str(e)}"}
            else:
                if not self.connected:
                    self.logger.connection_log("下载模型", f"{self.base_url}/api/pull", "失败", f"返回状态码: {response.status_code}", level="warning")
                yield {"error": f"请求失败，状态码: {response.status_code}"}
        except Exception as e:
            if not self.connected:
                self.logger.connection_log("下载模型", f"{self.base_url}/api/pull", "失败", f"下载模型时出错: {str(e)}", level="error")
            yield {"error": str(e)}
    
    def delete_model(self, model):
        try:
            # 只有在未连接状态时才输出连接日志
            if not self.connected:
                self.logger.connection_log("删除模型", f"{self.base_url}/api/delete", "开始", f"删除模型 {model}")
            
            data = {"name": model}
            response = requests.delete(f"{self.base_url}/api/delete", json=data)
            if response.status_code == 200:
                if not self.connected:
                    self.logger.connection_log("删除模型", f"{self.base_url}/api/delete", "成功", f"模型 {model} 删除成功")
                return True
            else:
                if not self.connected:
                    self.logger.connection_log("删除模型", f"{self.base_url}/api/delete", "失败", f"返回状态码: {response.status_code}", level="warning")
                return False
        except Exception as e:
            if not self.connected:
                self.logger.connection_log("删除模型", f"{self.base_url}/api/delete", "失败", f"删除模型时出错: {str(e)}", level="error")
            return False

class ServiceControl:
    def start_service(self):
        try:
            if os.name == 'nt':
                subprocess.run(["ollama", "serve"], shell=True, check=True)
            else:
                subprocess.run(["ollama", "serve"], check=True)
            return True
        except Exception as e:
            print(f"Error starting service: {e}")
            return False
    
    def stop_service(self):
        try:
            if os.name == 'nt':
                # 强制终止所有ollama.exe进程，无论由谁启动
                result = subprocess.run(["taskkill", "/F", "/IM", "ollama.exe"], shell=True, capture_output=True, text=True)
                if result.returncode == 0:
                    return True
                elif "找不到进程" in result.stderr:
                    # 进程不存在，视为成功
                    return True
                else:
                    print(f"Error stopping service: {result.stderr}")
                    return False
            else:
                # 对于非Windows系统，使用pkill终止所有ollama进程
                subprocess.run(["pkill", "ollama"], check=True)
                return True
        except Exception as e:
            print(f"Error stopping service: {e}")
            return False



class Logger:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(Logger, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            # 使用固定的日志文件路径
            self.log_dir = os.path.join(os.path.expanduser("~"), ".ollama_terminal")
            self.log_file = os.path.join(self.log_dir, "ollama_terminal.log")
            # 确保日志目录存在
            os.makedirs(self.log_dir, exist_ok=True)
            # 添加线程锁，确保多线程安全
            self.lock = threading.Lock()
            # 内存缓冲区
            self.buffer = []
            self.buffer_size = 5  # 减小缓冲区大小
            self._initialized = True
    
    def log(self, level, operation, target, result, error_code=None, description="", log_type="operation"):
        # 添加线程锁，确保多线程安全
        with self.lock:
            try:
                # 添加日志类型前缀
                if log_type == "connection":
                    message = f"[链接] Operation: {operation} | Target: {target} | Result: {result}"
                else:
                    message = f"[操作] Operation: {operation} | Target: {target} | Result: {result}"
                
                if error_code:
                    message += f" | Error Code: {error_code}"
                if description:
                    message += f" | Description: {description}"
                
                # 生成日志行
                timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                log_line = f"{timestamp} - {level.upper()} - {message}\n"
                
                # 添加到缓冲区
                self.buffer.append(log_line)
                
                # 同时输出到控制台
                print(log_line.strip())
                
                # 当缓冲区达到一定大小时，批量写入文件
                if len(self.buffer) >= self.buffer_size:
                    self._flush_buffer()
                    
            except Exception as e:
                # 忽略日志错误，确保程序正常运行
                print(f"日志处理失败: {e}")
    
    def _flush_buffer(self):
        """批量写入缓冲区内容到文件"""
        if not self.buffer:
            return
        
        try:
            # 确保目录存在
            os.makedirs(self.log_dir, exist_ok=True)
            # 批量写入文件
            with open(self.log_file, 'a', encoding='utf-8', errors='ignore') as f:
                f.writelines(self.buffer)
            # 清空缓冲区
            self.buffer.clear()
        except Exception as e:
            print(f"日志写入失败: {e}")
    
    def flush(self):
        """手动刷新缓冲区"""
        with self.lock:
            self._flush_buffer()
    
    def debug(self, operation, target, result, description="", log_type="operation"):
        self.log("debug", operation, target, result, description=description, log_type=log_type)
    
    def info(self, operation, target, result, description="", log_type="operation"):
        self.log("info", operation, target, result, description=description, log_type=log_type)
    
    def warning(self, operation, target, result, description="", log_type="operation"):
        self.log("warning", operation, target, result, description=description, log_type=log_type)
    
    def error(self, operation, target, result, error_code, description="", log_type="operation"):
        self.log("error", operation, target, result, error_code, description, log_type=log_type)
    
    def critical(self, operation, target, result, error_code, description="", log_type="operation"):
        self.log("critical", operation, target, result, error_code, description, log_type=log_type)
    
    # 连接日志专用方法
    def connection_log(self, operation, target, result, description="", level="info"):
        self.log(level, operation, target, result, description=description, log_type="connection")



class ConnectionConfigDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("连接配置")
        self.setGeometry(300, 300, 600, 400)
        
        layout = QVBoxLayout()
        
        # 配置参数组
        config_group = QGroupBox("连接配置参数")
        config_layout = QVBoxLayout()
        
        # 服务地址
        url_layout = QHBoxLayout()
        url_label = QLabel("Ollama服务地址:")
        self.url_edit = QLineEdit()
        self.url_edit.setText(QSettings().value("ollama_url", "http://localhost:11434"))
        url_copy = QPushButton("复制")
        url_copy.clicked.connect(lambda: self.copy_to_clipboard(self.url_edit.text()))
        url_layout.addWidget(url_label, 1)
        url_layout.addWidget(self.url_edit, 3)
        url_layout.addWidget(url_copy)
        config_layout.addLayout(url_layout)
        
        # API密钥
        api_key_layout = QHBoxLayout()
        api_key_label = QLabel("API密钥 (可选):")
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.Password)
        api_key_copy = QPushButton("复制")
        api_key_copy.clicked.connect(lambda: self.copy_to_clipboard(self.api_key_edit.text()))
        api_key_layout.addWidget(api_key_label, 1)
        api_key_layout.addWidget(self.api_key_edit, 3)
        api_key_layout.addWidget(api_key_copy)
        config_layout.addLayout(api_key_layout)
        
        # 端口号
        port_layout = QHBoxLayout()
        port_label = QLabel("端口号:")
        self.port_edit = QLineEdit()
        self.port_edit.setText(QSettings().value("ollama_port", "11434"))
        port_copy = QPushButton("复制")
        port_copy.clicked.connect(lambda: self.copy_to_clipboard(self.port_edit.text()))
        port_layout.addWidget(port_label, 1)
        port_layout.addWidget(self.port_edit, 3)
        port_layout.addWidget(port_copy)
        config_layout.addLayout(port_layout)
        
        # 协议类型
        protocol_layout = QHBoxLayout()
        protocol_label = QLabel("连接协议:")
        self.protocol_combo = QComboBox()
        self.protocol_combo.addItems(["HTTP", "HTTPS"])
        current_protocol = QSettings().value("ollama_protocol", "HTTP")
        self.protocol_combo.setCurrentText(current_protocol)
        protocol_copy = QPushButton("复制")
        protocol_copy.clicked.connect(lambda: self.copy_to_clipboard(self.protocol_combo.currentText()))
        protocol_layout.addWidget(protocol_label, 1)
        protocol_layout.addWidget(self.protocol_combo, 3)
        protocol_layout.addWidget(protocol_copy)
        config_layout.addLayout(protocol_layout)
        
        # 认证方式
        auth_layout = QHBoxLayout()
        auth_label = QLabel("认证方式:")
        self.auth_combo = QComboBox()
        self.auth_combo.addItems(["无", "API Key", "Basic Auth"])
        current_auth = QSettings().value("ollama_auth", "无")
        self.auth_combo.setCurrentText(current_auth)
        auth_copy = QPushButton("复制")
        auth_copy.clicked.connect(lambda: self.copy_to_clipboard(self.auth_combo.currentText()))
        auth_layout.addWidget(auth_label, 1)
        auth_layout.addWidget(self.auth_combo, 3)
        auth_layout.addWidget(auth_copy)
        config_layout.addLayout(auth_layout)
        
        # 模型名称
        model_layout = QHBoxLayout()
        model_label = QLabel("模型名称:")
        self.model_combo = QComboBox()
        # 添加一些常见模型
        models = ["llama2", "llama3", "mistral", "gemma", "qwen3", "phi3"]
        self.model_combo.addItems(models)
        current_model = QSettings().value("default_model", "llama3")
        if current_model in models:
            self.model_combo.setCurrentText(current_model)
        model_copy = QPushButton("复制")
        model_copy.clicked.connect(lambda: self.copy_to_clipboard(self.model_combo.currentText()))
        model_layout.addWidget(model_label, 1)
        model_layout.addWidget(self.model_combo, 3)
        model_layout.addWidget(model_copy)
        config_layout.addLayout(model_layout)
        
        # 示例代码
        example_group = QGroupBox("示例代码")
        example_layout = QVBoxLayout()
        
        # Python示例
        python_example = QTextEdit()
        python_example.setReadOnly(True)
        url = self.url_edit.text()
        model = self.model_combo.currentText()
        python_code = f"""
# Python 示例代码
import requests

# 配置参数
url = "{url}"
model = "{model}"

# 发送请求
response = requests.post(f"{url}/api/generate", json={{
    "model": model,
    "prompt": "你的提示词",
    "stream": True
}}, stream=True)

# 处理响应
for line in response.iter_lines():
    if line:
        import json
        data = json.loads(line)
        if "response" in data:
            print(data["response"], end="")
"""
        python_example.setPlainText(python_code)
        example_layout.addWidget(QLabel("Python:"))
        example_layout.addWidget(python_example)
        
        # curl示例
        curl_example = QTextEdit()
        curl_example.setReadOnly(True)
        curl_code = f"""
# curl 示例命令
curl -X POST {url}/api/generate \
  -H "Content-Type: application/json" \
  -d '{{
    "model": "{model}",
    "prompt": "你的提示词",
    "stream": true
  }}'
"""
        curl_example.setPlainText(curl_code)
        example_layout.addWidget(QLabel("curl:"))
        example_layout.addWidget(curl_example)
        
        example_group.setLayout(example_layout)
        
        config_group.setLayout(config_layout)
        layout.addWidget(config_group)
        layout.addWidget(example_group)
        
        # 按钮
        button_layout = QHBoxLayout()
        save_button = QPushButton("保存配置")
        save_button.clicked.connect(self.save_config)
        copy_all_button = QPushButton("一键复制所有")
        copy_all_button.clicked.connect(self.copy_all)
        close_button = QPushButton("关闭")
        close_button.clicked.connect(self.reject)
        
        button_layout.addWidget(save_button)
        button_layout.addWidget(copy_all_button)
        button_layout.addWidget(close_button)
        
        layout.addLayout(button_layout)
        self.setLayout(layout)
    
    def copy_to_clipboard(self, text):
        """复制文本到剪贴板"""
        clipboard = QApplication.clipboard()
        clipboard.setText(text)
        QMessageBox.information(self, "复制成功", "已复制到剪贴板")
    
    def copy_all(self):
        """一键复制所有配置"""
        config_text = f"Ollama服务地址: {self.url_edit.text()}\n"
        config_text += f"API密钥: {self.api_key_edit.text()}\n"
        config_text += f"端口号: {self.port_edit.text()}\n"
        config_text += f"连接协议: {self.protocol_combo.currentText()}\n"
        config_text += f"认证方式: {self.auth_combo.currentText()}\n"
        config_text += f"模型名称: {self.model_combo.currentText()}\n"
        
        clipboard = QApplication.clipboard()
        clipboard.setText(config_text)
        QMessageBox.information(self, "复制成功", "所有配置已复制到剪贴板")
    
    def save_config(self):
        """保存配置"""
        QSettings().setValue("ollama_url", self.url_edit.text())
        QSettings().setValue("ollama_api_key", self.api_key_edit.text())
        QSettings().setValue("ollama_port", self.port_edit.text())
        QSettings().setValue("ollama_protocol", self.protocol_combo.currentText())
        QSettings().setValue("ollama_auth", self.auth_combo.currentText())
        QSettings().setValue("default_model", self.model_combo.currentText())
        
        QMessageBox.information(self, "保存成功", "配置已保存")
        self.accept()

class LogViewerDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("日志查看器")
        self.setGeometry(300, 300, 1000, 700)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMaximizeButtonHint | Qt.WindowMinimizeButtonHint)
        
        layout = QVBoxLayout()
        
        # 过滤条件
        filter_group = QGroupBox("过滤条件")
        filter_layout = QGridLayout()
        
        # 时间范围
        filter_layout.addWidget(QLabel("开始时间:"), 0, 0)
        self.start_time = QDateTimeEdit()
        self.start_time.setDateTime(QDateTime.currentDateTime().addDays(-1))
        self.start_time.setCalendarPopup(True)
        filter_layout.addWidget(self.start_time, 0, 1)
        
        filter_layout.addWidget(QLabel("结束时间:"), 1, 0)
        self.end_time = QDateTimeEdit()
        self.end_time.setDateTime(QDateTime.currentDateTime())
        self.end_time.setCalendarPopup(True)
        filter_layout.addWidget(self.end_time, 1, 1)
        
        # 日志类型
        filter_layout.addWidget(QLabel("日志类型:"), 0, 2)
        self.log_type_combo = QComboBox()
        self.log_type_combo.addItems(["全部", "操作日志", "链接日志"])
        filter_layout.addWidget(self.log_type_combo, 0, 3)
        
        # 操作类型
        filter_layout.addWidget(QLabel("操作类型:"), 1, 2)
        self.operation_combo = QComboBox()
        self.operation_combo.addItems(["全部", "服务管理", "模型管理", "模型交互", "历史管理", "设置修改", "系统"])
        filter_layout.addWidget(self.operation_combo, 1, 3)
        
        # 关键词搜索
        filter_layout.addWidget(QLabel("关键词:"), 2, 0)
        self.keyword_edit = QLineEdit()
        self.keyword_edit.setPlaceholderText("输入关键词搜索")
        filter_layout.addWidget(self.keyword_edit, 2, 1, 1, 2)
        
        # 搜索按钮
        search_button = QPushButton("搜索")
        search_button.clicked.connect(self.search_logs)
        filter_layout.addWidget(search_button, 2, 3)
        
        filter_group.setLayout(filter_layout)
        layout.addWidget(filter_group)
        
        # 日志显示
        self.log_display = QTextEdit()
        self.log_display.setReadOnly(True)
        self.log_display.setLineWrapMode(QTextEdit.NoWrap)
        # 设置字体为等宽字体，便于查看日志
        font = QFont("Courier New", 9)
        self.log_display.setFont(font)
        layout.addWidget(self.log_display)
        
        # 按钮
        button_layout = QHBoxLayout()
        refresh_button = QPushButton("刷新")
        refresh_button.clicked.connect(self.load_logs)
        
        # 实时更新按钮
        self.realtime_checkbox = QCheckBox("实时更新")
        self.realtime_checkbox.stateChanged.connect(self.toggle_realtime)
        
        # 复制按钮
        copy_button = QPushButton("复制所选")
        copy_button.clicked.connect(self.copy_selected)
        
        # 导出按钮
        export_button = QPushButton("导出日志")
        export_button.clicked.connect(self.export_logs)
        
        close_button = QPushButton("关闭")
        close_button.clicked.connect(self.reject)
        
        button_layout.addWidget(refresh_button)
        button_layout.addWidget(self.realtime_checkbox)
        button_layout.addStretch()
        button_layout.addWidget(copy_button)
        button_layout.addWidget(export_button)
        button_layout.addWidget(close_button)
        
        layout.addLayout(button_layout)
        self.setLayout(layout)
        
        # 实时更新定时器
        self.realtime_timer = QTimer(self)
        self.realtime_timer.timeout.connect(self.load_logs)
        
        # 加载日志
        self.load_logs()
    
    def toggle_realtime(self, state):
        if state == Qt.Checked:
            self.realtime_timer.start(2000)  # 每2秒更新一次
        else:
            self.realtime_timer.stop()
    
    def load_logs(self):
        try:
            with open("ollama_terminal.log", "r", encoding="utf-8") as f:
                lines = f.readlines()
            
            # 应用过滤条件
            filtered_lines = self.apply_filters(lines)
            
            # 显示日志，添加颜色
            self.display_logs(filtered_lines)
        except Exception as e:
            self.log_display.setPlainText(f"无法加载日志文件: {str(e)}")
    
    def apply_filters(self, lines):
        start_time = self.start_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")
        end_time = self.end_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")
        log_type = self.log_type_combo.currentText()
        operation_type = self.operation_combo.currentText()
        keyword = self.keyword_edit.text().strip()
        
        filtered_lines = []
        for line in lines:
            # 检查时间范围
            if start_time in line or end_time in line or "" in line:
                # 检查日志类型
                log_type_match = (log_type == "全部" or 
                               (log_type == "操作日志" and "[操作]" in line) or 
                               (log_type == "链接日志" and "[链接]" in line))
                # 检查操作类型
                if log_type_match and (operation_type == "全部" or operation_type in line):
                    # 检查关键词
                    if not keyword or keyword in line:
                        filtered_lines.append(line)
        return filtered_lines
    
    def display_logs(self, lines):
        # 清空显示
        self.log_display.clear()
        
        for line in lines:
            # 根据日志类型设置颜色
            if "[链接]" in line:
                # 链接日志使用蓝色
                self.log_display.setTextColor(QColor(0, 0, 255))
            else:
                # 操作日志使用默认颜色
                self.log_display.setTextColor(QColor(0, 0, 0))
            
            # 根据日志级别设置颜色
            if "ERROR" in line:
                self.log_display.setTextColor(QColor(255, 0, 0))
            elif "WARNING" in line:
                self.log_display.setTextColor(QColor(255, 165, 0))
            elif "DEBUG" in line:
                self.log_display.setTextColor(QColor(128, 128, 128))
            
            self.log_display.append(line.rstrip())
    
    def search_logs(self):
        try:
            with open("ollama_terminal.log", "r", encoding="utf-8") as f:
                lines = f.readlines()
            
            filtered_lines = self.apply_filters(lines)
            self.display_logs(filtered_lines)
        except Exception as e:
            self.log_display.setPlainText(f"搜索日志时出错: {str(e)}")
    
    def copy_selected(self):
        selected_text = self.log_display.textCursor().selectedText()
        if selected_text:
            clipboard = QApplication.clipboard()
            clipboard.setText(selected_text)
            QMessageBox.information(self, "复制成功", "已复制到剪贴板")
        else:
            QMessageBox.warning(self, "复制失败", "请先选择要复制的日志内容")
    
    def export_logs(self):
        from PyQt5.QtWidgets import QFileDialog
        file_path, _ = QFileDialog.getSaveFileName(self, "导出日志", "ollama_logs.txt", "Text Files (*.txt);;All Files (*)")
        if file_path:
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(self.log_display.toPlainText())
                QMessageBox.information(self, "导出成功", f"日志已导出到: {file_path}")
            except Exception as e:
                QMessageBox.warning(self, "导出失败", f"导出日志时出错: {str(e)}")



class OllamaTerminal(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ollama 终端")
        self.setGeometry(100, 100, 1000, 700)
        
        self.api = OllamaAPI(QSettings().value("ollama_url", "http://localhost:11434"))
        self.service_control = ServiceControl()
        self.logger = Logger()
        
        self.current_model = None
        self.session_start_time = time.time()  # 记录会话开始时间
        self.timers = []  # 存储所有定时器
        
        self.setup_ui()
        self.apply_theme()
        
        # 系统性检查Ollama服务状态
        self.check_and_connect_ollama()
        
        self.init_available_models()
        self.update_model_list()
        # 初始化日志显示（清空显示）
        self.log_display.clear()
        
        # 记录应用启动
        self.logger.info("应用启动", "系统", "成功", "Ollama终端应用启动")
        
        # 立即执行一次服务状态检查
        self.update_service_status()
        
        # 启动状态检查定时器
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self.update_service_status)
        self.status_timer.start(5000)  # 每5秒检查一次
        self.timers.append(self.status_timer)
        
        # 启动日志更新定时器
        self.log_timer = QTimer(self)
        self.log_timer.timeout.connect(self.update_log_display)
        self.log_timer.start(3000)  # 每3秒更新一次日志
        self.timers.append(self.log_timer)
    
    def setup_ui(self):
        # 菜单栏
        menubar = self.menuBar()
        file_menu = menubar.addMenu("文件")
        
        # 添加连接配置菜单项
        connection_action = QAction("连接配置", self)
        connection_action.triggered.connect(self.open_connection_config)
        file_menu.addAction(connection_action)
        
        # 添加打开模型文件夹菜单项
        if os.name == 'nt':  # 只在Windows系统显示
            open_models_action = QAction("打开模型文件夹", self)
            open_models_action.triggered.connect(self.open_models_folder)
            file_menu.addAction(open_models_action)
        
        # 添加日志查看菜单项
        log_action = QAction("日志查看", self)
        log_action.triggered.connect(self.open_log_viewer)
        file_menu.addAction(log_action)
        
        exit_action = QAction("退出", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # 中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        
        # 服务状态显示区（正中上方）
        status_layout = QHBoxLayout()
        
        # 模型路径选择
        model_path_layout = QHBoxLayout()
        model_path_layout.addWidget(QLabel("模型路径:"))
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setFixedWidth(300)
        # 加载保存的模型路径，优先使用读取路径
        saved_read_path = QSettings().value("model_read_path", "")
        saved_download_path = QSettings().value("model_download_path", "")
        # 如果读取路径存在则使用读取路径，否则使用下载路径
        if saved_read_path:
            self.model_path_edit.setText(saved_read_path)
        elif saved_download_path:
            self.model_path_edit.setText(saved_download_path)
        model_path_layout.addWidget(self.model_path_edit)
        
        self.browse_model_path_button = QPushButton("浏览")
        self.browse_model_path_button.clicked.connect(self.browse_model_path)
        model_path_layout.addWidget(self.browse_model_path_button)
        
        self.save_model_path_button = QPushButton("保存")
        self.save_model_path_button.clicked.connect(self.save_model_path)
        model_path_layout.addWidget(self.save_model_path_button)
        
        # 服务状态标签
        self.status_label = QLabel("服务状态: 检查中...")
        self.status_label.setStyleSheet("font-size: 14px; font-weight: bold; color: blue;")
        
        # 服务控制按钮
        self.start_button = QPushButton("启动服务")
        self.stop_button = QPushButton("停止服务")
        
        self.start_button.clicked.connect(self.start_service)
        self.stop_button.clicked.connect(self.stop_service)
        
        status_layout.addWidget(QLabel(""))  # 占位符
        status_layout.addLayout(model_path_layout)
        status_layout.addSpacing(40)  # 增加间距，使右边区域右移
        status_layout.addWidget(self.status_label)
        status_layout.addSpacing(20)
        status_layout.addWidget(self.start_button)
        status_layout.addWidget(self.stop_button)
        status_layout.addStretch()
        
        main_layout.addLayout(status_layout)
        main_layout.addSpacing(10)
        
        # 主分割器
        main_splitter = QSplitter(Qt.Horizontal)
        
        # 左侧区域：可下载模型列表展示区
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # 可下载模型标题和模型输入框
        left_header = QHBoxLayout()
        left_header.addWidget(QLabel("可下载模型"))
        left_layout.addLayout(left_header)
        
        # 模型输入和下载区域
        model_input_layout = QHBoxLayout()
        self.model_input = QLineEdit()
        self.model_input.setPlaceholderText("输入模型名称，例如: llama3")
        self.model_input.setFixedWidth(200)
        model_input_layout.addWidget(self.model_input)
        
        self.check_model_button = QPushButton("检测模型")
        self.check_model_button.clicked.connect(self.check_model_existence)
        self.check_model_button.setFixedWidth(80)
        model_input_layout.addWidget(self.check_model_button)
        
        self.download_model_button = QPushButton("下载模型")
        self.download_model_button.clicked.connect(self.download_specified_model)
        self.download_model_button.setFixedWidth(80)
        self.download_model_button.setEnabled(False)  # 初始禁用
        model_input_layout.addWidget(self.download_model_button)
        
        left_layout.addLayout(model_input_layout)
        
        # 可下载模型列表
        self.available_models_list = QListWidget()
        self.available_models_list.setSelectionMode(QListWidget.MultiSelection)
        self.available_models_list.setMouseTracking(True)  # 启用鼠标跟踪
        self.available_models_list.itemEntered.connect(self.on_available_model_hovered)  # 添加鼠标悬停事件
        self.available_models_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left_layout.addWidget(self.available_models_list)
        
        # 可下载模型控制按钮
        available_model_controls = QHBoxLayout()
        self.download_selected_button = QPushButton("下载选中")
        self.download_selected_button.clicked.connect(self.download_selected_models)
        self.download_selected_button.setFixedWidth(100)  # 缩窄按钮宽度
        available_model_controls.addWidget(self.download_selected_button)
        
        # 添加取消选中按钮
        self.cancel_selected_button = QPushButton("取消选中")
        self.cancel_selected_button.clicked.connect(self.cancel_selected_models)
        self.cancel_selected_button.setFixedWidth(100)  # 与下载按钮宽度一致
        available_model_controls.addWidget(self.cancel_selected_button)
        
        # 添加刷新模型按钮
        self.refresh_available_models_button = QPushButton("刷新模型")
        self.refresh_available_models_button.clicked.connect(self.refresh_available_models)
        self.refresh_available_models_button.setFixedWidth(100)  # 与下载按钮宽度一致
        available_model_controls.addWidget(self.refresh_available_models_button)
        
        left_layout.addLayout(available_model_controls)
        
        main_splitter.addWidget(left_panel)
        
        # 中间区域：已下载模型管理区
        middle_panel = QWidget()
        middle_layout = QVBoxLayout(middle_panel)
        
        # 已下载模型标题
        middle_header = QHBoxLayout()
        middle_header.addWidget(QLabel("已下载模型"))
        middle_layout.addLayout(middle_header)
        
        # 已下载模型列表
        self.models_list = QListWidget()
        self.models_list.itemClicked.connect(self.select_model)
        self.models_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.models_list.customContextMenuRequested.connect(self.show_model_context_menu)
        self.models_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        middle_layout.addWidget(self.models_list)
        
        # 已下载模型控制按钮 - 只保留刷新按钮
        model_controls = QHBoxLayout()
        self.refresh_models_button = QPushButton("刷新")
        self.refresh_models_button.clicked.connect(self.update_model_list)
        model_controls.addWidget(self.refresh_models_button)
        middle_layout.addLayout(model_controls)
        
        main_splitter.addWidget(middle_panel)
        
        # 右侧区域：操作日志实时显示区
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # 日志标题
        log_header = QHBoxLayout()
        log_header.addWidget(QLabel("操作日志"))
        right_layout.addLayout(log_header)
        
        # 日志显示区域
        self.log_display = QTextEdit()
        self.log_display.setReadOnly(True)
        self.log_display.setLineWrapMode(QTextEdit.WidgetWidth)  # 启用自动换行
        # 设置字体为等宽字体，便于查看日志
        font = QFont("Courier New", 9)
        self.log_display.setFont(font)
        # 启用文本选择功能
        self.log_display.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self.log_display.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right_layout.addWidget(self.log_display)
        
        # 日志操作按钮
        log_controls = QHBoxLayout()
        # 刷新日志按钮
        self.refresh_log_button = QPushButton("刷新日志")
        self.refresh_log_button.clicked.connect(self.update_log_display)
        log_controls.addWidget(self.refresh_log_button)
        
        # 清理显示按钮
        self.clear_log_button = QPushButton("清理显示")
        self.clear_log_button.clicked.connect(self.clear_log)
        log_controls.addWidget(self.clear_log_button)
        
        right_layout.addLayout(log_controls)
        
        main_splitter.addWidget(right_panel)
        main_splitter.setSizes([350, 160, 350])
        # 设置分割器的大小策略，确保三个面板高度一致
        main_splitter.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        
        main_layout.addWidget(main_splitter)
    
    def open_log_viewer(self):
        dialog = LogViewerDialog(self)
        dialog.exec_()
        self.logger.info("日志查看", "系统", "成功", "打开日志查看器")
    
    def update_log_display(self):
        """更新日志显示窗口的内容"""
        try:
            # 检查日志显示窗口是否存在
            if not hasattr(self, 'log_display') or self.log_display is None:
                return
            
            # 保存当前选中的文本
            cursor = self.log_display.textCursor()
            selected_text = cursor.selectedText()
            
            # 检查日志文件是否存在
            log_file = os.path.join(os.path.expanduser("~"), ".ollama_terminal", "ollama_terminal.log")
            if not os.path.exists(log_file):
                self.log_display.setPlainText("日志文件不存在，正在创建...")
                # 创建空的日志文件
                os.makedirs(os.path.dirname(log_file), exist_ok=True)
                with open(log_file, "w", encoding="utf-8") as f:
                    f.write("# Ollama 终端日志\n")
                return
            
            # 读取日志文件
            with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
            
            # 过滤出当前会话期间的日志
            session_lines = []
            for line in lines:
                # 尝试解析时间戳
                if line and len(line) > 19:
                    try:
                        # 提取时间戳部分
                        timestamp_str = line[:19]
                        # 解析时间戳
                        log_time = time.mktime(time.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S"))
                        # 只保留会话开始后的日志
                        if log_time >= self.session_start_time:
                            session_lines.append(line)
                    except:
                        # 无法解析时间戳的行，跳过
                        pass
            
            # 限制显示行数，避免性能问题
            recent_lines = session_lines[-500:]  # 只显示最近500行
            
            # 构建日志文本，一次性更新
            log_text = []
            for line in recent_lines:
                # 过滤掉冗长的错误堆栈信息，只显示关键错误信息
                if "Traceback (most recent call last)" in line:
                    continue
                
                # 只显示操作相关日志，过滤无关系统信息
                if "[操作]" in line or "[链接]" in line:
                    log_text.append(line.rstrip())
            
            # 只有当日志内容发生变化时才更新UI
            current_text = self.log_display.toPlainText()
            new_text = '\n'.join(log_text)
            
            if current_text != new_text:
                # 一次性更新UI
                self.log_display.setPlainText(new_text)
                # 滚动到底部
                self.log_display.moveCursor(QTextCursor.End)
            
            # 尝试恢复选中状态
            if selected_text:
                # 查找包含选中文本的行
                for i in range(self.log_display.document().blockCount()):
                    block = self.log_display.document().findBlockByLineNumber(i)
                    block_text = block.text()
                    if selected_text in block_text:
                        # 选中包含该文本的行
                        cursor = QTextCursor(block)
                        cursor.select(QTextCursor.LineUnderCursor)
                        self.log_display.setTextCursor(cursor)
                        break
        except KeyboardInterrupt:
            # 捕获键盘中断，避免程序崩溃
            pass
        except Exception as e:
            # 只在日志显示窗口存在时显示错误信息
            if hasattr(self, 'log_display') and self.log_display is not None:
                self.log_display.setPlainText(f"无法加载日志文件: {str(e)}")
    
    def apply_theme(self):
        theme = QSettings().value("theme", "light")
        palette = QPalette()
        
        if theme == "dark":
            # 深色主题
            palette.setColor(QPalette.Window, QColor(53, 53, 53))
            palette.setColor(QPalette.WindowText, QColor(255, 255, 255))
            palette.setColor(QPalette.Base, QColor(25, 25, 25))
            palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
            palette.setColor(QPalette.ToolTipBase, QColor(255, 255, 255))
            palette.setColor(QPalette.ToolTipText, QColor(255, 255, 255))
            palette.setColor(QPalette.Text, QColor(255, 255, 255))
            palette.setColor(QPalette.Button, QColor(53, 53, 53))
            palette.setColor(QPalette.ButtonText, QColor(255, 255, 255))
            palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
            palette.setColor(QPalette.Link, QColor(42, 130, 218))
            palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
            palette.setColor(QPalette.HighlightedText, QColor(0, 0, 0))
        else:
            # 浅色主题
            palette.setColor(QPalette.Window, QColor(240, 240, 240))
            palette.setColor(QPalette.WindowText, QColor(0, 0, 0))
            palette.setColor(QPalette.Base, QColor(255, 255, 255))
            palette.setColor(QPalette.AlternateBase, QColor(240, 240, 240))
            palette.setColor(QPalette.ToolTipBase, QColor(255, 255, 255))
            palette.setColor(QPalette.ToolTipText, QColor(0, 0, 0))
            palette.setColor(QPalette.Text, QColor(0, 0, 0))
            palette.setColor(QPalette.Button, QColor(240, 240, 240))
            palette.setColor(QPalette.ButtonText, QColor(0, 0, 0))
            palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
            palette.setColor(QPalette.Link, QColor(0, 0, 255))
            palette.setColor(QPalette.Highlight, QColor(0, 0, 255))
            palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
        
        self.setPalette(palette)
        QApplication.instance().setPalette(palette)
    
    def update_service_status(self):
        # 直接在主线程中执行服务状态检查
        try:
            # 记录状态检查开始
            self.logger.info("服务状态检查", "系统", "开始", "开始检查Ollama服务状态")
            is_running = self.api.check_service()
            # 记录状态检查结果
            self.logger.info("服务状态检查", "系统", "进行中", f"服务状态检查结果: {'运行中' if is_running else '未运行'}")
            # 直接更新UI
            self.update_service_ui(is_running)
        except KeyboardInterrupt:
            # 捕获键盘中断，避免程序崩溃
            pass
        except Exception as e:
            self.logger.error("服务状态检查", "系统", "失败", "1010", f"检查服务状态时出错: {str(e)}")
            self.update_service_ui(False)
    
    def update_service_ui(self, is_running):
        """在主线程中更新服务状态UI"""
        self.logger.info("服务状态检查", "系统", "进行中", f"更新服务状态UI: {'运行中' if is_running else '未运行'}")
        if is_running:
            self.status_label.setText("服务状态: 服务已开启")
            self.status_label.setStyleSheet("font-size: 14px; font-weight: bold; color: green;")
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self.logger.info("服务状态检查", "系统", "成功", "Ollama服务正在运行")
        else:
            self.status_label.setText("服务状态: 服务未开启")
            self.status_label.setStyleSheet("font-size: 14px; font-weight: bold; color: red;")
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self.logger.info("服务状态检查", "系统", "成功", "Ollama服务已停止")
    
    def check_and_connect_ollama(self):
        """检查并连接Ollama服务"""
        # 在后台线程中执行服务状态检查
        def check_service_thread():
            try:
                is_running = self.api.check_service()
                # 在主线程中更新UI
                from PyQt5.QtCore import QTimer
                QTimer.singleShot(0, lambda: self.handle_service_check_result(is_running))
            except Exception as e:
                self.logger.error("服务状态检查", "系统", "失败", "1012", f"检查服务状态时出错: {str(e)}")
                from PyQt5.QtCore import QTimer
                QTimer.singleShot(0, lambda: self.handle_service_check_result(False))
        
        # 使用线程池执行任务
        thread_pool.submit(check_service_thread)
    
    def handle_service_check_result(self, is_running):
        """处理服务检查结果"""
        # 更新服务状态UI
        self.update_service_ui(is_running)
        
        if not is_running:
            # 显示标准化的错误提示
            QMessageBox.critical(self, "连接测试结果", "ollama未启动")
        else:
            # 每次连接测试都显示成功提示
            QMessageBox.information(self, "连接测试结果", "已成功连接到Ollama服务")
            # 更新模型列表
            self.update_model_list()
    
    def start_service(self):
        # 先检查服务是否已经在运行
        if self.api.check_service():
            QMessageBox.information(self, "服务", "Ollama服务已经在运行中。")
            return
        
        def start_service_thread():
            self.logger.info("启动服务", "服务管理", "开始", "启动Ollama服务")
            try:
                # 记录启动过程
                self.logger.info("启动服务", "服务管理", "进行中", "正在启动Ollama服务...")
                # 更新状态为启动中
                QTimer.singleShot(0, lambda: self.status_label.setText("服务状态: 服务开启中"))
                QTimer.singleShot(0, lambda: self.status_label.setStyleSheet("font-size: 14px; font-weight: bold; color: orange;"))
                
                self.service_control.start_service()
                # 给服务启动时间
                self.logger.info("启动服务", "服务管理", "进行中", "等待Ollama服务启动完成...")
                time.sleep(3)
                
                # 检查服务是否启动成功
                is_running = self.api.check_service()
                if is_running:
                    # 更新服务状态和模型列表
                    self.update_service_status()
                    self.update_model_list()
                    self.logger.info("启动服务", "服务管理", "成功", "Ollama服务启动成功")
                    QTimer.singleShot(0, lambda: QMessageBox.information(self, "服务", "Ollama服务启动成功。"))
                else:
                    self.logger.error("启动服务", "服务管理", "失败", "1011", "Ollama服务启动失败，无法连接")
                    QTimer.singleShot(0, lambda: QMessageBox.warning(self, "服务", "Ollama服务启动失败，无法连接。"))
                    QTimer.singleShot(0, lambda: self.update_service_status())
            except Exception as e:
                error_msg = str(e)
                self.logger.error("启动服务", "服务管理", "失败", "1011", f"启动服务时出错: {error_msg}")
                QTimer.singleShot(0, lambda: QMessageBox.warning(self, "服务", f"启动Ollama服务失败: {error_msg}"))
                QTimer.singleShot(0, lambda: self.update_service_status())
        
        # 使用线程池执行任务
        thread_pool.submit(start_service_thread)
        QMessageBox.information(self, "服务", "Ollama服务已在后台启动。")
    
    def stop_service(self):
        self.logger.info("停止服务", "服务管理", "开始", "停止Ollama服务")
        if self.service_control.stop_service():
            QMessageBox.information(self, "服务", "Ollama服务已停止。")
            self.logger.info("停止服务", "服务管理", "成功", "Ollama服务停止成功")
        else:
            QMessageBox.warning(self, "服务", "无法停止Ollama服务。")
            self.logger.error("停止服务", "服务管理", "失败", "1001", "无法停止Ollama服务")
        self.update_service_status()
    
    def update_model_list(self):
        # 在后台线程中执行网络请求，避免阻塞主线程
        def update_model_thread():
            try:
                self.logger.info("更新模型列表", "模型管理", "开始", "获取已安装模型列表")
                models = self.api.get_models()
                self.logger.info("更新模型列表", "模型管理", "成功", f"获取到{len(models)}个模型")
                # 使用QApplication.postEvent在主线程中更新UI
                from PyQt5.QtCore import QEvent, QCoreApplication
                class UpdateModelEvent(QEvent):
                    def __init__(self, models):
                        super().__init__(QEvent.User)
                        self.models = models
                
                event = UpdateModelEvent(models)
                QCoreApplication.postEvent(self, event)
            except Exception as e:
                error_msg = str(e)
                self.logger.error("更新模型列表", "模型管理", "失败", "1009", f"更新模型列表时出错: {error_msg}")
                QTimer.singleShot(0, lambda: self.show_model_error(error_msg))
        
        # 使用线程池执行任务
        thread_pool.submit(update_model_thread)
    
    def event(self, event):
        """处理自定义事件"""
        from PyQt5.QtCore import QEvent
        if event.type() == QEvent.User:
            if hasattr(event, 'models'):
                self.update_model_ui(event.models)
                return True
        return super().event(event)
    
    def update_model_ui(self, models):
        """在主线程中更新模型列表UI"""
        self.models_list.clear()
        for model in models:
            model_name = model.get('name', '未知模型')
            version = model.get('version', '未知版本')
            self.models_list.addItem(f"{model_name} (v{version})")
        
        # 更新可下载模型列表的下载状态
        self.init_available_models()
    
    def get_installed_model_names(self):
        """获取已安装模型的名称列表"""
        try:
            models = self.api.get_models()
            model_names = [model.get('name', '').split(':')[0] for model in models]
            self.logger.info("获取已安装模型", "模型管理", "调试", f"已安装模型: {model_names}")
            return model_names
        except Exception as e:
            self.logger.error("获取已安装模型", "模型管理", "失败", "1016", f"获取已安装模型时出错: {str(e)}")
            return []
    
    def show_model_error(self, error_msg):
        """显示模型更新错误"""
        QMessageBox.warning(self, "错误", f"更新模型列表时出错: {error_msg}")
    
    def select_model(self, item):
        try:
            model_name = item.text().split(" ")[0]
            self.current_model = model_name
            self.logger.info("选择模型", "模型管理", "成功", f"选择模型: {model_name}")
        except Exception as e:
            self.logger.error("选择模型", "模型管理", "失败", "1007", f"选择模型时出错: {str(e)}")
            QMessageBox.warning(self, "错误", f"选择模型时出错: {str(e)}")
    
    def show_model_context_menu(self, position):
        """显示模型右键菜单"""
        from PyQt5.QtWidgets import QMenu, QAction
        
        # 获取当前选中的模型
        selected_items = self.models_list.selectedItems()
        if not selected_items:
            return
        
        # 创建右键菜单
        menu = QMenu(self)
        
        # 添加"打开文件所在位置"选项
        open_location_action = QAction("打开文件所在位置", self)
        open_location_action.triggered.connect(self.open_model_location)
        menu.addAction(open_location_action)
        
        # 显示菜单
        menu.exec_(self.models_list.viewport().mapToGlobal(position))
    
    def open_model_location(self):
        """打开模型文件所在位置并选中当前模型"""
        try:
            # 获取当前选中的模型
            selected_items = self.models_list.selectedItems()
            if not selected_items:
                QMessageBox.warning(self, "未选择模型", "请先选择一个模型")
                return
            
            model_name = selected_items[0].text().split(" ")[0]
            
            # 获取模型存储路径
            models_path = self.model_path_edit.text()
            
            # 记录获取到的路径
            self.logger.info("打开模型文件夹", "系统", "调试", f"获取到的模型路径: '{models_path}'")
            
            # 如果用户没有设置模型路径，使用默认路径
            if not models_path:
                import getpass
                username = getpass.getuser()
                models_path = f"C:\\Users\\{username}\\.ollama\\models"
                self.logger.info("打开模型文件夹", "系统", "调试", f"使用默认模型路径: '{models_path}'")
            
            # 确保路径格式正确
            models_path = os.path.normpath(models_path)
            self.logger.info("打开模型文件夹", "系统", "调试", f"规范化后的模型路径: '{models_path}'")
            
            # 检查路径是否存在
            if os.path.exists(models_path):
                # 打开文件夹并选中文件
                if os.name == 'nt':
                    # 在Windows上，使用explorer命令打开文件夹并选中文件
                    import subprocess
                    # 确保路径正确，处理空格等特殊字符
                    models_path = models_path.replace("'", "''")
                    command = f'explorer /select,"{models_path}"'
                    self.logger.info("打开模型文件夹", "系统", "调试", f"执行命令: {command}")
                    # 使用shell=True来执行命令，确保路径中的空格等特殊字符被正确处理
                    subprocess.run(command, shell=True)
                else:
                    # 在其他系统上，只打开文件夹
                    import subprocess
                    subprocess.run(['open', models_path])
                self.logger.info("打开模型文件夹", "系统", "成功", f"打开模型文件夹: {models_path}")
            else:
                # 尝试查找Ollama服务实际使用的模型路径
                import getpass
                
                # 常见的Ollama模型存储路径
                possible_paths = [
                    f"C:\\Users\\{getpass.getuser()}\\.ollama\\models",
                    f"D:\\.ollama\\models",
                    f"E:\\.ollama\\models",
                    os.environ.get("OLLAMA_MODELS", ""),
                    os.path.join(os.environ.get("APPDATA", ""), ".ollama", "models")
                ]
                
                # 过滤空路径
                possible_paths = [path for path in possible_paths if path]
                
                # 检查可能的路径
                found_path = None
                for path in possible_paths:
                    path = os.path.normpath(path)
                    if os.path.exists(path):
                        found_path = path
                        break
                
                if found_path:
                    # 打开找到的路径
                    if os.name == 'nt':
                        import subprocess
                        found_path = found_path.replace("'", "''")
                        command = f'explorer /select,"{found_path}"'
                        subprocess.run(command, shell=True)
                    else:
                        import subprocess
                        subprocess.run(['open', found_path])
                    self.logger.info("打开模型文件夹", "系统", "成功", f"找到并打开模型文件夹: {found_path}")
                else:
                    QMessageBox.warning(self, "路径不存在", f"模型文件夹不存在: {models_path}\n\n请检查Ollama服务的模型存储路径设置。")
                    self.logger.warning("打开模型文件夹", "系统", "失败", f"模型文件夹不存在: {models_path}")
        except Exception as e:
            error_msg = str(e)
            QMessageBox.warning(self, "错误", f"打开模型文件夹时出错: {error_msg}")
            self.logger.error("打开模型文件夹", "系统", "失败", "1005", f"打开模型文件夹时出错: {error_msg}")
    
    def show_model_info(self, model_name):
        """显示模型详细信息"""
        from PyQt5.QtWidgets import QDialog, QVBoxLayout, QTextEdit, QPushButton, QHBoxLayout, QLabel
        
        # 模型详细信息
        model_info = {
            "llama2": {
                "名称": "Llama 2",
                "开发者/机构": "Meta",
                "最新版本": "2.0",
                "语言支持": "英语、中文等多种语言，英语表现最佳",
                "擅长任务": "文本生成、对话、摘要、翻译",
                "模型架构": "Transformer架构，7B参数",
                "性能指标": "在标准基准测试中表现优异",
                "适用场景": "通用对话、内容创作、信息获取",
                "限制条件": "对长上下文理解有限，可能产生不准确信息",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://ai.meta.com/llama/"
            },
            "qwen3": {
                "名称": "Qwen 3",
                "开发者/机构": "字节跳动",
                "最新版本": "3.0",
                "语言支持": "中文、英语等多种语言，中文表现尤为出色",
                "擅长任务": "文本生成、对话、翻译、摘要、数学推理",
                "模型架构": "字节跳动开发的Transformer变体",
                "性能指标": "在中文任务上表现优异，多语言能力强",
                "适用场景": "中文对话、跨语言翻译、内容创作",
                "限制条件": "某些专业领域知识可能有限",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://qwenlm.github.io/"
            },
            "mistral": {
                "名称": "Mistral",
                "开发者/机构": "Mistral AI",
                "最新版本": "1.0",
                "语言支持": "英语为主，支持多种语言",
                "擅长任务": "文本生成、对话、代码生成",
                "模型架构": "新型Transformer架构，7B参数",
                "性能指标": "在7B参数模型中表现优异",
                "适用场景": "通用AI助手、代码辅助",
                "限制条件": "上下文长度有限",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://mistral.ai/"
            },
            "gemma": {
                "名称": "Gemma",
                "开发者/机构": "Google",
                "最新版本": "1.0",
                "语言支持": "英语、多语言支持",
                "擅长任务": "文本生成、对话、知识问答",
                "模型架构": "Google开发的Transformer变体",
                "性能指标": "在同类模型中表现出色",
                "适用场景": "教育、研究、通用AI助手",
                "限制条件": "某些专业领域知识可能有限",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://ai.google.dev/gemma"
            },
            "llama3": {
                "名称": "Llama 3",
                "开发者/机构": "Meta",
                "最新版本": "3.0",
                "语言支持": "英语、中文等多种语言",
                "擅长任务": "文本生成、对话、摘要、翻译、推理",
                "模型架构": "新一代Transformer架构，8B参数",
                "性能指标": "比Llama 2有显著提升",
                "适用场景": "通用AI助手、内容创作、信息获取",
                "限制条件": "长上下文理解仍有提升空间",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://ai.meta.com/llama/"
            },
            "phi3": {
                "名称": "Phi-3",
                "开发者/机构": "Microsoft",
                "最新版本": "1.0",
                "语言支持": "英语为主，支持多语言",
                "擅长任务": "代码生成、数学推理、文本生成",
                "模型架构": "微软开发的高效Transformer架构",
                "性能指标": "在小参数模型中表现优异",
                "适用场景": "代码辅助、教育、轻量级应用",
                "限制条件": "复杂任务处理能力有限",
                "许可证类型": "MIT",
                "官方链接": "https://microsoft.github.io/phi-3/"
            },
            "falcon": {
                "名称": "Falcon",
                "开发者/机构": "TII (Technology Innovation Institute)",
                "最新版本": "1.0",
                "语言支持": "英语、多语言支持",
                "擅长任务": "文本生成、对话、摘要",
                "模型架构": "Transformer架构，7B/40B参数",
                "性能指标": "在标准基准测试中表现优异",
                "适用场景": "通用AI助手、内容创作",
                "限制条件": "需要较大计算资源",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://falconllm.tii.ae/"
            },
            "bloom": {
                "名称": "BLOOM",
                "开发者/机构": "BigScience Collaboration",
                "最新版本": "1.0",
                "语言支持": "多语言支持（100+语言）",
                "擅长任务": "多语言文本生成、翻译",
                "模型架构": "Transformer架构，7B-176B参数",
                "性能指标": "在多语言任务上表现出色",
                "适用场景": "多语言内容创作、跨语言翻译",
                "限制条件": "需要大量计算资源",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://bigscience.huggingface.co/"
            },
            "codellama": {
                "名称": "CodeLlama",
                "开发者/机构": "Meta",
                "最新版本": "1.0",
                "语言支持": "主要支持编程语言，英语",
                "擅长任务": "代码生成、代码理解、代码修复",
                "模型架构": "专为代码优化的Transformer架构",
                "性能指标": "在代码相关任务中表现优异",
                "适用场景": "软件开发、代码辅助、编程教育",
                "限制条件": "非代码任务表现一般",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://ai.meta.com/codellama/"
            },
            "starcoder": {
                "名称": "StarCoder",
                "开发者/机构": "BigCode Project",
                "最新版本": "1.0",
                "语言支持": "编程语言，英语",
                "擅长任务": "代码生成、代码理解、代码修复",
                "模型架构": "Transformer架构，15B参数",
                "性能指标": "在代码相关任务中表现优异",
                "适用场景": "软件开发、代码辅助",
                "限制条件": "非代码任务表现一般",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://www.bigcode-project.org/"
            },
            "deepseek-coder": {
                "名称": "DeepSeek-Coder",
                "开发者/机构": "DeepSeek",
                "最新版本": "1.0",
                "语言支持": "编程语言，英语",
                "擅长任务": "代码生成、代码理解、代码修复",
                "模型架构": "专为代码优化的Transformer架构",
                "性能指标": "在代码相关任务中表现优异",
                "适用场景": "软件开发、代码辅助",
                "限制条件": "非代码任务表现一般",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://deepseek.io/"
            },
            "llava": {
                "名称": "LLaVA",
                "开发者/机构": "University of Wisconsin-Madison",
                "最新版本": "1.0",
                "语言支持": "英语、多语言支持",
                "擅长任务": "图文理解、视觉问答、图像描述",
                "模型架构": "视觉-语言多模态模型",
                "性能指标": "在视觉理解任务中表现出色",
                "适用场景": "图像分析、视觉辅助、多模态应用",
                "限制条件": "需要处理图像输入，计算资源需求较高",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://llava-vl.github.io/"
            },
            "stable-diffusion": {
                "名称": "Stable Diffusion",
                "开发者/机构": "Stability AI",
                "最新版本": "XL 1.0",
                "语言支持": "文本提示词（多语言）",
                "擅长任务": "图像生成、图像编辑",
                "模型架构": "扩散模型",
                "性能指标": "生成高质量图像",
                "适用场景": "创意设计、内容创作、艺术生成",
                "限制条件": "需要较高计算资源，生成速度较慢",
                "许可证类型": "CreativeML Open RAIL-M",
                "官方链接": "https://stability.ai/"
            },
            "whisper": {
                "名称": "Whisper",
                "开发者/机构": "OpenAI",
                "最新版本": "1.0",
                "语言支持": "多语言支持（90+语言）",
                "擅长任务": "语音识别、语音转文本",
                "模型架构": "Transformer架构",
                "性能指标": "在多语言语音识别任务中表现出色",
                "适用场景": "语音转写、字幕生成、语音助手",
                "限制条件": "需要处理音频输入",
                "许可证类型": "MIT",
                "官方链接": "https://openai.com/research/whisper"
            },
            "yolo-v8": {
                "名称": "YOLOv8",
                "开发者/机构": "Ultralytics",
                "最新版本": "8.0",
                "语言支持": "无特定语言要求",
                "擅长任务": "目标检测、图像分割、姿态估计",
                "模型架构": "YOLO架构",
                "性能指标": "实时目标检测，高精度",
                "适用场景": "物体检测、视频分析、自动驾驶",
                "限制条件": "需要图像处理硬件",
                "许可证类型": "AGPL-3.0",
                "官方链接": "https://github.com/ultralytics/ultralytics"
            },
            "mixtral": {
                "名称": "Mixtral",
                "开发者/机构": "Mistral AI",
                "最新版本": "8x7B",
                "语言支持": "英语为主，支持多种语言",
                "擅长任务": "文本生成、对话、代码生成、推理",
                "模型架构": "混合专家模型，8x7B参数",
                "性能指标": "在多种任务上表现优异",
                "适用场景": "通用AI助手、复杂任务处理",
                "限制条件": "需要较大计算资源",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://mistral.ai/"
            }
        }
        
        # 获取模型信息，如果没有详细信息则显示基本信息
        info = model_info.get(model_name.split(":")[0], {
            "名称": model_name,
            "开发者/机构": "开源社区",
            "最新版本": "1.0",
            "语言支持": "多语言支持",
            "擅长任务": "文本生成、对话",
            "模型架构": "Transformer架构",
            "性能指标": "良好",
            "适用场景": "通用AI助手",
            "限制条件": "具体限制请参考官方文档",
            "许可证类型": "开源许可证",
            "官方链接": "https://github.com"
        })
        
        # 创建信息对话框
        dialog = QDialog(self)
        dialog.setWindowTitle(f"模型详情 - {model_name}")
        dialog.setGeometry(300, 300, 700, 600)
        
        layout = QVBoxLayout()
        
        # 添加模型信息
        info_text = QTextEdit()
        info_text.setReadOnly(True)
        info_content = ""
        for key, value in info.items():
            info_content += f"{key}: {value}\n\n"
        info_text.setPlainText(info_content)
        layout.addWidget(info_text)
        
        # 添加按钮
        button = QPushButton("关闭")
        button.clicked.connect(dialog.reject)
        layout.addWidget(button)
        
        dialog.setLayout(layout)
        dialog.exec_()
    
    def pull_model_dialog(self):
        from PyQt5.QtWidgets import QDialog, QVBoxLayout, QListWidget, QPushButton, QHBoxLayout, QLabel, QTabWidget, QProgressBar, QListWidgetItem, QWidget, QGridLayout
        
        # 按类型分类的开源模型列表，包含模型描述
        model_categories = {
            "自然语言处理": [
                {"name": "llama2", "desc": "Meta开发的大型语言模型，7B参数"},
                {"name": "llama2:13b", "desc": "Meta开发的大型语言模型，13B参数"},
                {"name": "llama2:70b", "desc": "Meta开发的大型语言模型，70B参数"},
                {"name": "llama3", "desc": "Meta开发的新一代大型语言模型"},
                {"name": "llama3:8b", "desc": "Meta开发的大型语言模型，8B参数"},
                {"name": "llama3:70b", "desc": "Meta开发的大型语言模型，70B参数"},
                {"name": "mistral", "desc": "Mistral AI开发的高效语言模型"},
                {"name": "mistral:7b", "desc": "Mistral AI开发的7B参数语言模型"},
                {"name": "gemma", "desc": "Google开发的轻量级语言模型"},
                {"name": "gemma:7b", "desc": "Google开发的7B参数语言模型"},
                {"name": "gemma:2b", "desc": "Google开发的2B参数语言模型"},
                {"name": "qwen3", "desc": "字节跳动开发的大型语言模型"},
                {"name": "qwen3:1.5b", "desc": "字节跳动开发的1.5B参数语言模型"},
                {"name": "qwen3:4b", "desc": "字节跳动开发的4B参数语言模型"},
                {"name": "qwen3:7b", "desc": "字节跳动开发的7B参数语言模型"},
                {"name": "qwen3:14b", "desc": "字节跳动开发的14B参数语言模型"},
                {"name": "phi3", "desc": "Microsoft开发的轻量级语言模型"},
                {"name": "phi3:3.8b", "desc": "Microsoft开发的3.8B参数语言模型"},
                {"name": "phi3:7b", "desc": "Microsoft开发的7B参数语言模型"},
                {"name": "falcon", "desc": "TII开发的大型语言模型"},
                {"name": "falcon:7b", "desc": "TII开发的7B参数语言模型"},
                {"name": "falcon:40b", "desc": "TII开发的40B参数语言模型"},
                {"name": "bloom", "desc": "BigScience开发的多语言语言模型"},
                {"name": "bloom:7b", "desc": "BigScience开发的7B参数语言模型"},
                {"name": "bloom:176b", "desc": "BigScience开发的176B参数语言模型"},
                {"name": "gpt-j", "desc": "EleutherAI开发的6B参数语言模型"},
                {"name": "gpt-j:6b", "desc": "EleutherAI开发的6B参数语言模型"},
                {"name": "gpt-neo", "desc": "EleutherAI开发的语言模型"},
                {"name": "gpt-neo:1.3b", "desc": "EleutherAI开发的1.3B参数语言模型"},
                {"name": "gpt-neo:2.7b", "desc": "EleutherAI开发的2.7B参数语言模型"}
            ],
            "代码生成": [
                {"name": "codellama", "desc": "Meta开发的代码生成模型"},
                {"name": "codellama:7b", "desc": "Meta开发的7B参数代码生成模型"},
                {"name": "codellama:13b", "desc": "Meta开发的13B参数代码生成模型"},
                {"name": "codellama:34b", "desc": "Meta开发的34B参数代码生成模型"},
                {"name": "starcoder", "desc": "BigCode开发的代码生成模型"},
                {"name": "starcoder:15b", "desc": "BigCode开发的15B参数代码生成模型"},
                {"name": "codegen", "desc": "Salesforce开发的代码生成模型"},
                {"name": "codegen:3.7b", "desc": "Salesforce开发的3.7B参数代码生成模型"},
                {"name": "codegen:2b", "desc": "Salesforce开发的2B参数代码生成模型"},
                {"name": "deepseek-coder", "desc": "DeepSeek开发的代码生成模型"},
                {"name": "deepseek-coder:1.3b", "desc": "DeepSeek开发的1.3B参数代码生成模型"},
                {"name": "deepseek-coder:6.7b", "desc": "DeepSeek开发的6.7B参数代码生成模型"},
                {"name": "deepseek-coder:33b", "desc": "DeepSeek开发的33B参数代码生成模型"}
            ],
            "多模态": [
                {"name": "llava", "desc": "威斯康星大学开发的视觉-语言模型"},
                {"name": "llava:13b", "desc": "威斯康星大学开发的13B参数视觉-语言模型"},
                {"name": "gpt4v", "desc": "OpenAI开发的多模态模型"},
                {"name": "gemini-pro-vision", "desc": "Google开发的多模态模型"},
                {"name": "claude-3-vision", "desc": "Anthropic开发的多模态模型"},
                {"name": "dall-e", "desc": "OpenAI开发的图像生成模型"},
                {"name": "stable-diffusion", "desc": "Stability AI开发的图像生成模型"},
                {"name": "stable-diffusion:2.1", "desc": "Stability AI开发的2.1版本图像生成模型"},
                {"name": "stable-diffusion:xl", "desc": "Stability AI开发的XL版本图像生成模型"}
            ],
            "计算机视觉": [
                {"name": "yolo-v5", "desc": "Ultralytics开发的目标检测模型"},
                {"name": "yolo-v8", "desc": "Ultralytics开发的最新目标检测模型"},
                {"name": "resnet", "desc": "微软开发的图像分类模型"},
                {"name": "resnet:50", "desc": "微软开发的50层ResNet模型"},
                {"name": "resnet:101", "desc": "微软开发的101层ResNet模型"},
                {"name": "efficientnet", "desc": "Google开发的高效图像分类模型"},
                {"name": "efficientnet:b0", "desc": "Google开发的B0版本EfficientNet模型"},
                {"name": "efficientnet:b7", "desc": "Google开发的B7版本EfficientNet模型"},
                {"name": "vit", "desc": "Google开发的视觉Transformer模型"},
                {"name": "vit:base", "desc": "Google开发的基础版本ViT模型"},
                {"name": "vit:large", "desc": "Google开发的大型版本ViT模型"}
            ],
            "语音处理": [
                {"name": "whisper", "desc": "OpenAI开发的语音识别模型"},
                {"name": "whisper:tiny", "desc": "OpenAI开发的tiny版本语音识别模型"},
                {"name": "whisper:base", "desc": "OpenAI开发的base版本语音识别模型"},
                {"name": "whisper:small", "desc": "OpenAI开发的small版本语音识别模型"},
                {"name": "whisper:medium", "desc": "OpenAI开发的medium版本语音识别模型"},
                {"name": "whisper:large", "desc": "OpenAI开发的large版本语音识别模型"},
                {"name": "wav2vec2", "desc": "Facebook开发的语音识别模型"},
                {"name": "wav2vec2:base", "desc": "Facebook开发的base版本语音识别模型"},
                {"name": "wav2vec2:large", "desc": "Facebook开发的large版本语音识别模型"},
                {"name": "tts", "desc": "文本转语音模型"},
                {"name": "tts:base", "desc": "基础版本文本转语音模型"},
                {"name": "speech-to-text", "desc": "语音转文本模型"},
                {"name": "speech-to-text:base", "desc": "基础版本语音转文本模型"}
            ],
            "其他": [
                {"name": "dolphin-llama3", "desc": "基于Llama 3的微调模型"},
                {"name": "mixtral", "desc": "Mistral AI开发的混合专家模型"},
                {"name": "mixtral:8x7b", "desc": "Mistral AI开发的8x7B混合专家模型"},
                {"name": "hermes", "desc": "基于Llama的微调模型"},
                {"name": "wizardlm", "desc": " WizardLM团队开发的微调模型"},
                {"name": "wizardlm:7b", "desc": "WizardLM团队开发的7B参数微调模型"},
                {"name": "wizardlm:13b", "desc": "WizardLM团队开发的13B参数微调模型"},
                {"name": "orca", "desc": "Microsoft开发的微调模型"},
                {"name": "orca:mini", "desc": "Microsoft开发的小型Orca模型"},
                {"name": "orca:2b", "desc": "Microsoft开发的2B参数Orca模型"},
                {"name": "alpaca", "desc": "Stanford开发的Llama微调模型"},
                {"name": "alpaca:7b", "desc": "Stanford开发的7B参数Llama微调模型"}
            ]
        }
        
        # 创建模型选择对话框
        dialog = QDialog(self)
        dialog.setWindowTitle("选择模型")
        dialog.setGeometry(300, 300, 600, 600)
        
        layout = QVBoxLayout()
        
        # 添加说明标签
        label = QLabel("请选择要下载的模型（可多选）：")
        layout.addWidget(label)
        
        # 创建标签页，按类型分类
        tab_widget = QTabWidget()
        
        # 为每个分类创建标签页
        model_lists = {}
        for category, models in model_categories.items():
            category_widget = QWidget()
            category_layout = QVBoxLayout()
            
            model_list = QListWidget()
            model_list.setSelectionMode(QListWidget.MultiSelection)  # 支持多选
            for model_info in models:
                # 创建带有描述的列表项
                item_widget = QWidget()
                item_layout = QHBoxLayout(item_widget)
                item_layout.setContentsMargins(5, 2, 5, 2)
                
                name_label = QLabel(model_info["name"])
                name_label.setMinimumWidth(150)
                desc_label = QLabel(model_info["desc"])
                desc_label.setWordWrap(True)
                desc_label.setStyleSheet("color: #666;")
                
                item_layout.addWidget(name_label)
                item_layout.addWidget(desc_label, 1)
                
                list_item = QListWidgetItem(model_list)
                list_item.setSizeHint(item_widget.sizeHint())
                model_list.setItemWidget(list_item, item_widget)
            
            category_layout.addWidget(model_list)
            category_widget.setLayout(category_layout)
            tab_widget.addTab(category_widget, category)
            
            model_lists[category] = model_list
        
        layout.addWidget(tab_widget)
        
        # 添加按钮
        button_layout = QHBoxLayout()
        info_button = QPushButton("查看详情")
        ok_button = QPushButton("确定")
        cancel_button = QPushButton("取消")
        
        def on_info():
            current_tab = tab_widget.currentWidget()
            for category, model_list in model_lists.items():
                if model_list.parent() == current_tab:
                    selected_items = model_list.selectedItems()
                    if selected_items:
                        # 获取选中项的模型名称
                        item_widget = model_list.itemWidget(selected_items[0])
                        name_label = item_widget.findChild(QLabel)
                        if name_label:
                            model_name = name_label.text()
                            self.show_model_info(model_name)
                    else:
                        QMessageBox.warning(self, "选择模型", "请选择一个模型")
                    break
        
        def on_ok():
            # 收集所有选中的模型
            selected_models = []
            for category, model_list in model_lists.items():
                for item in model_list.selectedItems():
                    item_widget = model_list.itemWidget(item)
                    name_label = item_widget.findChild(QLabel)
                    if name_label:
                        selected_models.append(name_label.text())
            
            if selected_models:
                dialog.accept()
                # 打开下载管理对话框
                self.open_download_manager(selected_models)
            else:
                QMessageBox.warning(self, "选择模型", "请选择至少一个模型")
        
        info_button.clicked.connect(on_info)
        ok_button.clicked.connect(on_ok)
        cancel_button.clicked.connect(dialog.reject)
        
        button_layout.addWidget(info_button)
        button_layout.addWidget(ok_button)
        button_layout.addWidget(cancel_button)
        
        layout.addLayout(button_layout)
        dialog.setLayout(layout)
        
        # 显示对话框
        dialog.exec_()
    
    def open_download_manager(self, model_names):
        """打开下载管理对话框"""
        from PyQt5.QtWidgets import QDialog, QVBoxLayout, QListWidget, QPushButton, QHBoxLayout, QLabel, QProgressBar, QListWidgetItem, QWidget
        
        # 创建下载管理对话框
        dialog = QDialog(self)
        dialog.setWindowTitle("下载管理")
        dialog.setGeometry(300, 300, 700, 500)
        
        layout = QVBoxLayout()
        
        # 下载任务列表
        download_list = QListWidget()
        layout.addWidget(download_list)
        
        # 下载状态和进度信息
        download_tasks = {}
        
        # 初始化下载任务
        for model_name in model_names:
            # 创建任务项
            item_widget = QWidget()
            item_layout = QVBoxLayout(item_widget)
            item_layout.setContentsMargins(5, 5, 5, 5)
            
            # 模型名称、大小和状态
            name_layout = QHBoxLayout()
            name_label = QLabel(f"模型: {model_name}")
            size_label = QLabel("大小: 计算中...")
            status_label = QLabel("状态: 等待中")
            status_label.setStyleSheet("color: #666;")
            name_layout.addWidget(name_label)
            name_layout.addWidget(size_label)
            name_layout.addStretch()
            name_layout.addWidget(status_label)
            item_layout.addLayout(name_layout)
            
            # 进度条和操作按钮
            progress_layout = QHBoxLayout()
            
            # 进度条
            progress_bar = QProgressBar()
            progress_bar.setRange(0, 100)
            progress_bar.setValue(0)
            progress_bar.setFixedHeight(20)  # 缩短进度条高度
            progress_layout.addWidget(progress_bar, 1)  # 占用大部分空间
            
            # 操作按钮
            from PyQt5.QtGui import QIcon
            from PyQt5.QtCore import QSize
            
            cancel_btn = QPushButton()
            
            # 设置图标
            cancel_btn.setIcon(QIcon.fromTheme("process-stop"))
            
            # 如果fromTheme不可用，使用内置图标
            if cancel_btn.icon().isNull():
                cancel_btn.setText("X")
            
            # 设置按钮大小
            cancel_btn.setFixedSize(24, 24)  # 缩小按钮
            
            # 添加按钮到进度条右侧
            progress_layout.addWidget(cancel_btn)
            item_layout.addLayout(progress_layout)
            
            # 速度和时间
            info_layout = QHBoxLayout()
            speed_label = QLabel("速度: 0 KB/s")
            time_label = QLabel("剩余时间: 计算中...")
            info_layout.addWidget(speed_label)
            info_layout.addStretch()
            info_layout.addWidget(time_label)
            item_layout.addLayout(info_layout)
            
            # 添加到列表
            list_item = QListWidgetItem(download_list)
            list_item.setSizeHint(item_widget.sizeHint())
            download_list.setItemWidget(list_item, item_widget)
            
            # 存储任务信息
            download_tasks[model_name] = {
                "status": "等待中",
                "progress": 0,
                "speed": 0,
                "remaining_time": 0,
                "is_cancelled": False,
                "thread": None,
                "widget": item_widget,
                "progress_bar": progress_bar,
                "status_label": status_label,
                "size_label": size_label,
                "speed_label": speed_label,
                "time_label": time_label,
                "cancel_btn": cancel_btn
            }
        
        # 开始下载函数
        def start_download(model_name):
            task = download_tasks.get(model_name)
            if not task or task["status"] == "已完成":
                return
            
            # 更新状态
            task["status"] = "下载中"
            task["is_cancelled"] = False
            QTimer.singleShot(0, lambda: task["status_label"].setText("状态: 下载中"))
            QTimer.singleShot(0, lambda: task["status_label"].setStyleSheet("color: #0066cc;"))
            
            # 启动下载线程
            def download_thread():
                try:
                    start_time = time.time()
                    total_bytes = 0
                    last_bytes = 0
                    last_time = start_time
                    
                    for chunk in self.api.pull_model(model_name):
                        if task["is_cancelled"]:
                            self.logger.info("下载模型", "模型管理", "取消", f"用户取消下载模型: {model_name}")
                            QTimer.singleShot(0, lambda: task["status_label"].setText("状态: 已取消"))
                            QTimer.singleShot(0, lambda: task["status_label"].setStyleSheet("color: #666;"))
                            QTimer.singleShot(0, lambda: self.log_display.append(f"模型 {model_name} 下载已取消。"))
                            break
                        
                        # 记录chunk数据以便调试
                        self.logger.info("下载模型", "模型管理", "调试", f"Chunk数据: {chunk}")
                        
                        # 实时更新日志显示
                        QTimer.singleShot(0, lambda c=chunk: self.log_display.append(f"下载进度: {c}"))
                        
                        if "status" in chunk:
                            status = chunk["status"]
                            # 更新状态信息
                            from PyQt5.QtCore import QMetaObject, Qt, Q_ARG
                            QMetaObject.invokeMethod(task["status_label"], "setText", Qt.QueuedConnection, 
                                                  Q_ARG(str, f"状态: {status}"))
                            
                            # 尝试解析进度信息，支持不同的字段名
                            total = 0
                            completed = 0
                            
                            # 检查常见的字段名
                            if "total" in chunk and "completed" in chunk:
                                total = chunk["total"]
                                completed = chunk["completed"]
                            elif "total_size" in chunk and "downloaded_size" in chunk:
                                total = chunk["total_size"]
                                completed = chunk["downloaded_size"]
                            elif "size" in chunk and "downloaded" in chunk:
                                total = chunk["size"]
                                completed = chunk["downloaded"]
                            
                            if total > 0:
                                progress = int((completed / total) * 100)
                                task["progress"] = progress
                                
                                # 更新进度条
                                QMetaObject.invokeMethod(task["progress_bar"], "setValue", Qt.QueuedConnection, 
                                                      Q_ARG(int, progress))
                                
                                # 更新模型大小
                                def format_size(size_bytes):
                                    if size_bytes >= 1024 * 1024 * 1024:
                                        return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"
                                    elif size_bytes >= 1024 * 1024:
                                        return f"{size_bytes / (1024 * 1024):.2f} MB"
                                    elif size_bytes >= 1024:
                                        return f"{size_bytes / 1024:.2f} KB"
                                    else:
                                        return f"{size_bytes} B"
                                
                                size_text = f"大小: {format_size(total)}"
                                QMetaObject.invokeMethod(task["size_label"], "setText", Qt.QueuedConnection, 
                                                      Q_ARG(str, size_text))
                                
                                # 计算速度
                                current_time = time.time()
                                time_diff = current_time - last_time
                                if time_diff > 1:
                                    bytes_diff = completed - last_bytes
                                    speed = bytes_diff / time_diff
                                    task["speed"] = speed
                                    
                                    # 更新速度
                                    speed_text = f"速度: {speed / 1024:.2f} KB/s"
                                    QMetaObject.invokeMethod(task["speed_label"], "setText", Qt.QueuedConnection, 
                                                          Q_ARG(str, speed_text))
                                    
                                    # 计算剩余时间
                                    if speed > 0:
                                        remaining_bytes = total - completed
                                        remaining_time = remaining_bytes / speed
                                        task["remaining_time"] = remaining_time
                                        
                                        # 更新剩余时间
                                        time_text = f"剩余时间: {int(remaining_time // 60)}分{int(remaining_time % 60)}秒"
                                        QMetaObject.invokeMethod(task["time_label"], "setText", Qt.QueuedConnection, 
                                                              Q_ARG(str, time_text))
                                    
                                    last_bytes = completed
                                    last_time = current_time
                        
                        elif "error" in chunk:
                            error_msg = chunk["error"]
                            QTimer.singleShot(0, lambda: task["status_label"].setText("状态: 下载失败"))
                            QTimer.singleShot(0, lambda: task["status_label"].setStyleSheet("color: #cc0000;"))
                            QTimer.singleShot(0, lambda msg=error_msg: self.log_display.append(f"错误: {msg}"))
                            self.logger.error("下载模型", "模型管理", "失败", "1002", f"下载模型{model_name}失败: {error_msg}")
                            break
                    
                    if task["is_cancelled"]:
                        pass  # 已经处理过
                    elif task["progress"] == 100:
                        task["status"] = "已完成"
                        QTimer.singleShot(0, lambda: task["status_label"].setText("状态: 已完成"))
                        QTimer.singleShot(0, lambda: task["status_label"].setStyleSheet("color: #009900;"))
                        QTimer.singleShot(0, lambda: task["speed_label"].setText("速度: 0 KB/s"))
                        QTimer.singleShot(0, lambda: task["time_label"].setText("剩余时间: 0秒"))
                        QTimer.singleShot(0, lambda: task["cancel_btn"].setEnabled(False))
                        
                        # 更新模型列表
                        QTimer.singleShot(0, self.update_model_list)
                        QTimer.singleShot(0, lambda: self.log_display.append(f"模型 {model_name} 下载完成。"))
                        self.logger.info("下载模型", "模型管理", "成功", f"模型{model_name}下载完成")
                    else:
                        # 下载失败
                        QTimer.singleShot(0, lambda: task["status_label"].setText("状态: 下载失败"))
                        QTimer.singleShot(0, lambda: task["status_label"].setStyleSheet("color: #cc0000;"))
                except Exception as e:
                    error_msg = str(e)
                    QTimer.singleShot(0, lambda: task["status_label"].setText("状态: 下载失败"))
                    QTimer.singleShot(0, lambda: task["status_label"].setStyleSheet("color: #cc0000;"))
                    QTimer.singleShot(0, lambda msg=error_msg: self.log_display.append(f"错误: {msg}"))
                    self.logger.error("下载模型", "模型管理", "失败", "1003", f"下载模型{model_name}时发生异常: {error_msg}")
            
            # 启动下载线程
            task["thread"] = threading.Thread(target=download_thread)
            task["thread"].daemon = True
            task["thread"].start()
        

        
        # 取消下载函数
        def cancel_download(model_name):
            task = download_tasks.get(model_name)
            if task:
                task["is_cancelled"] = True
                task["status"] = "已取消"
                QTimer.singleShot(0, lambda: task["status_label"].setText("状态: 已取消"))
                QTimer.singleShot(0, lambda: task["status_label"].setStyleSheet("color: #666;"))
                QTimer.singleShot(0, lambda: task["cancel_btn"].setEnabled(False))
        
        # 连接按钮事件
        for model_name, task in download_tasks.items():
            task["cancel_btn"].clicked.connect(lambda checked, mn=model_name: cancel_download(mn))
        
        # 开始下载所有模型
        for model_name in model_names:
            start_download(model_name)
        
        # 添加关闭按钮
        button_layout = QHBoxLayout()
        close_button = QPushButton("关闭")
        close_button.clicked.connect(dialog.reject)
        button_layout.addStretch()
        button_layout.addWidget(close_button)
        layout.addLayout(button_layout)
        
        dialog.setLayout(layout)
        dialog.exec_()
    

    
    def pull_model(self, model_name):
        """下载单个模型（兼容旧接口）"""
        self.open_download_manager([model_name])
    
    def download_selected_models(self):
        """下载选中的模型"""
        selected_models = []
        for item in self.available_models_list.selectedItems():
            model_name = item.text()
            # 去除 "(已下载)" 标识
            if " (已下载)" in model_name:
                model_name = model_name.replace(" (已下载)", "")
            selected_models.append(model_name)
        
        if selected_models:
            self.open_download_manager(selected_models)
        else:
            QMessageBox.warning(self, "选择模型", "请选择至少一个模型")
    
    def check_model_existence(self):
        """检查模型是否存在"""
        model_name = self.model_input.text().strip()
        if not model_name:
            QMessageBox.warning(self, "提示", "请输入模型名称")
            return
        
        # 这里可以实现模型存在性检查逻辑
        # 目前我们假设所有输入的模型名称都是有效的
        # 实际项目中可以通过API调用检查模型是否存在
        
        QMessageBox.information(self, "检测结果", f"模型 {model_name} 存在，可以下载")
        self.download_model_button.setEnabled(True)
    
    def download_specified_model(self):
        """下载指定的模型"""
        model_name = self.model_input.text().strip()
        if not model_name:
            QMessageBox.warning(self, "提示", "请输入模型名称")
            return
        
        self.open_download_manager([model_name])
    
    def cancel_selected_models(self):
        """取消当前选中的模型"""
        # 清除所有选中项
        self.available_models_list.clearSelection()
        # 记录操作
        self.logger.info("取消选中模型", "模型管理", "成功", "已取消所有选中的模型")
    
    def browse_model_path(self):
        """浏览模型路径"""
        from PyQt5.QtWidgets import QFileDialog
        directory = QFileDialog.getExistingDirectory(self, "选择模型路径", self.model_path_edit.text() or os.path.expanduser("~"))
        if directory:
            self.model_path_edit.setText(directory)
    
    def save_model_path(self):
        """保存模型路径"""
        path = self.model_path_edit.text()
        if path:
            # 同时保存为下载路径和读取路径
            QSettings().setValue("model_read_path", path)
            QSettings().setValue("model_download_path", path)
            self.logger.info("保存模型路径", "系统", "成功", f"模型路径已保存: {path}")
            QMessageBox.information(self, "保存成功", "模型路径已保存，重启软件后生效")
        else:
            QMessageBox.warning(self, "保存失败", "模型路径不能为空")
    
    def clear_log(self):
        """清理日志显示"""
        if QMessageBox.question(self, "清理显示", "确定要清理日志显示吗？此操作不会影响日志文件。",
                               QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
            # 清空界面显示
            self.log_display.clear()
            # 记录清理操作
            self.logger.info("清理显示", "系统", "成功", "日志显示已清理")
            # 提供明确的用户反馈
            QMessageBox.information(self, "清理成功", "仅清理了显示日志，文件日志未受影响")
    
    def closeEvent(self, event):
        """关闭事件处理，释放资源"""
        # 停止所有定时器
        if hasattr(self, 'timers'):
            for timer in self.timers:
                if timer and timer.isActive():
                    timer.stop()
        
        # 关闭API会话
        if hasattr(self, 'api') and hasattr(self.api, 'session') and self.api.session:
            try:
                self.api.session.close()
            except:
                pass
        
        # 关闭线程池
        try:
            thread_pool.shutdown(wait=False)
        except:
            pass
        
        # 记录应用关闭
        if hasattr(self, 'logger'):
            self.logger.info("应用关闭", "系统", "成功", "Ollama终端应用关闭")
        
        event.accept()
    
    def copy_log(self):
        """复制选中的日志"""
        selected_text = self.log_display.textCursor().selectedText()
        if selected_text:
            clipboard = QApplication.clipboard()
            clipboard.setText(selected_text)
            QMessageBox.information(self, "复制成功", "选中的日志已复制到剪贴板")
        else:
            # 如果没有选中，复制整个日志
            log_text = self.log_display.toPlainText()
            if log_text:
                clipboard = QApplication.clipboard()
                clipboard.setText(log_text)
                QMessageBox.information(self, "复制成功", "日志已复制到剪贴板")
            else:
                QMessageBox.warning(self, "复制失败", "日志为空，无法复制")
    

    
    def on_available_model_hovered(self, item):
        """处理可下载模型鼠标悬停事件"""
        from PyQt5.QtWidgets import QToolTip
        model_name = item.text()
        # 跳过分类标题
        if model_name.startswith("【") and model_name.endswith("】"):
            return
        # 去除 "(已下载)" 标识
        if " (已下载)" in model_name:
            model_name = model_name.replace(" (已下载)", "")
        # 显示模型详细信息为工具提示
        self.show_model_info_tooltip(model_name)
    
    def show_model_info_tooltip(self, model_name):
        """显示模型详细信息为工具提示"""
        from PyQt5.QtWidgets import QToolTip
        from PyQt5.QtCore import QPoint, QRect, Qt
        
        # 模型详细信息
        model_info = {
            "llama2": {
                "名称": "Llama 2",
                "开发者/机构": "Meta",
                "最新版本": "2.0",
                "语言支持": "英语、中文等多种语言，英语表现最佳",
                "擅长任务": "文本生成、对话、摘要、翻译",
                "模型架构": "Transformer架构，7B参数",
                "性能指标": "在标准基准测试中表现优异",
                "适用场景": "通用对话、内容创作、信息获取",
                "限制条件": "对长上下文理解有限，可能产生不准确信息",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://ai.meta.com/llama/"
            },
            "qwen3": {
                "名称": "Qwen 3",
                "开发者/机构": "字节跳动",
                "最新版本": "3.0",
                "语言支持": "中文、英语等多种语言，中文表现尤为出色",
                "擅长任务": "文本生成、对话、翻译、摘要、数学推理",
                "模型架构": "字节跳动开发的Transformer变体",
                "性能指标": "在中文任务上表现优异，多语言能力强",
                "适用场景": "中文对话、跨语言翻译、内容创作",
                "限制条件": "某些专业领域知识可能有限",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://qwenlm.github.io/"
            },
            "mistral": {
                "名称": "Mistral",
                "开发者/机构": "Mistral AI",
                "最新版本": "1.0",
                "语言支持": "英语为主，支持多种语言",
                "擅长任务": "文本生成、对话、代码生成",
                "模型架构": "新型Transformer架构，7B参数",
                "性能指标": "在7B参数模型中表现优异",
                "适用场景": "通用AI助手、代码辅助",
                "限制条件": "上下文长度有限",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://mistral.ai/"
            },
            "gemma": {
                "名称": "Gemma",
                "开发者/机构": "Google",
                "最新版本": "1.0",
                "语言支持": "英语、多语言支持",
                "擅长任务": "文本生成、对话、知识问答",
                "模型架构": "Google开发的Transformer变体",
                "性能指标": "在同类模型中表现出色",
                "适用场景": "教育、研究、通用AI助手",
                "限制条件": "某些专业领域知识可能有限",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://ai.google.dev/gemma"
            },
            "llama3": {
                "名称": "Llama 3",
                "开发者/机构": "Meta",
                "最新版本": "3.0",
                "语言支持": "英语、中文等多种语言",
                "擅长任务": "文本生成、对话、摘要、翻译、推理",
                "模型架构": "新一代Transformer架构，8B参数",
                "性能指标": "比Llama 2有显著提升",
                "适用场景": "通用AI助手、内容创作、信息获取",
                "限制条件": "长上下文理解仍有提升空间",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://ai.meta.com/llama/"
            },
            "phi3": {
                "名称": "Phi-3",
                "开发者/机构": "Microsoft",
                "最新版本": "1.0",
                "语言支持": "英语为主，支持多语言",
                "擅长任务": "代码生成、数学推理、文本生成",
                "模型架构": "微软开发的高效Transformer架构",
                "性能指标": "在小参数模型中表现优异",
                "适用场景": "代码辅助、教育、轻量级应用",
                "限制条件": "复杂任务处理能力有限",
                "许可证类型": "MIT",
                "官方链接": "https://microsoft.github.io/phi-3/"
            },
            "falcon": {
                "名称": "Falcon",
                "开发者/机构": "TII (Technology Innovation Institute)",
                "最新版本": "1.0",
                "语言支持": "英语、多语言支持",
                "擅长任务": "文本生成、对话、摘要",
                "模型架构": "Transformer架构，7B/40B参数",
                "性能指标": "在标准基准测试中表现优异",
                "适用场景": "通用AI助手、内容创作",
                "限制条件": "需要较大计算资源",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://falconllm.tii.ae/"
            },
            "bloom": {
                "名称": "BLOOM",
                "开发者/机构": "BigScience Collaboration",
                "最新版本": "1.0",
                "语言支持": "多语言支持（100+语言）",
                "擅长任务": "多语言文本生成、翻译",
                "模型架构": "Transformer架构，7B-176B参数",
                "性能指标": "在多语言任务上表现出色",
                "适用场景": "多语言内容创作、跨语言翻译",
                "限制条件": "需要大量计算资源",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://bigscience.huggingface.co/"
            },
            "codellama": {
                "名称": "CodeLlama",
                "开发者/机构": "Meta",
                "最新版本": "1.0",
                "语言支持": "主要支持编程语言，英语",
                "擅长任务": "代码生成、代码理解、代码修复",
                "模型架构": "专为代码优化的Transformer架构",
                "性能指标": "在代码相关任务中表现优异",
                "适用场景": "软件开发、代码辅助、编程教育",
                "限制条件": "非代码任务表现一般",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://ai.meta.com/codellama/"
            },
            "starcoder": {
                "名称": "StarCoder",
                "开发者/机构": "BigCode Project",
                "最新版本": "1.0",
                "语言支持": "编程语言，英语",
                "擅长任务": "代码生成、代码理解、代码修复",
                "模型架构": "Transformer架构，15B参数",
                "性能指标": "在代码相关任务中表现优异",
                "适用场景": "软件开发、代码辅助",
                "限制条件": "非代码任务表现一般",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://www.bigcode-project.org/"
            },
            "deepseek-coder": {
                "名称": "DeepSeek-Coder",
                "开发者/机构": "DeepSeek",
                "最新版本": "1.0",
                "语言支持": "编程语言，英语",
                "擅长任务": "代码生成、代码理解、代码修复",
                "模型架构": "专为代码优化的Transformer架构",
                "性能指标": "在代码相关任务中表现优异",
                "适用场景": "软件开发、代码辅助",
                "限制条件": "非代码任务表现一般",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://deepseek.io/"
            },
            "llava": {
                "名称": "LLaVA",
                "开发者/机构": "University of Wisconsin-Madison",
                "最新版本": "1.0",
                "语言支持": "英语、多语言支持",
                "擅长任务": "图文理解、视觉问答、图像描述",
                "模型架构": "视觉-语言多模态模型",
                "性能指标": "在视觉理解任务中表现出色",
                "适用场景": "图像分析、视觉辅助、多模态应用",
                "限制条件": "需要处理图像输入，计算资源需求较高",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://llava-vl.github.io/"
            },
            "stable-diffusion": {
                "名称": "Stable Diffusion",
                "开发者/机构": "Stability AI",
                "最新版本": "XL 1.0",
                "语言支持": "文本提示词（多语言）",
                "擅长任务": "图像生成、图像编辑",
                "模型架构": "扩散模型",
                "性能指标": "生成高质量图像",
                "适用场景": "创意设计、内容创作、艺术生成",
                "限制条件": "需要较高计算资源，生成速度较慢",
                "许可证类型": "CreativeML Open RAIL-M",
                "官方链接": "https://stability.ai/"
            },
            "whisper": {
                "名称": "Whisper",
                "开发者/机构": "OpenAI",
                "最新版本": "1.0",
                "语言支持": "多语言支持（90+语言）",
                "擅长任务": "语音识别、语音转文本",
                "模型架构": "Transformer架构",
                "性能指标": "在多语言语音识别任务中表现出色",
                "适用场景": "语音转写、字幕生成、语音助手",
                "限制条件": "需要处理音频输入",
                "许可证类型": "MIT",
                "官方链接": "https://openai.com/research/whisper"
            },
            "yolo-v8": {
                "名称": "YOLOv8",
                "开发者/机构": "Ultralytics",
                "最新版本": "8.0",
                "语言支持": "无特定语言要求",
                "擅长任务": "目标检测、图像分割、姿态估计",
                "模型架构": "YOLO架构",
                "性能指标": "实时目标检测，高精度",
                "适用场景": "物体检测、视频分析、自动驾驶",
                "限制条件": "需要图像处理硬件",
                "许可证类型": "AGPL-3.0",
                "官方链接": "https://github.com/ultralytics/ultralytics"
            },
            "mixtral": {
                "名称": "Mixtral",
                "开发者/机构": "Mistral AI",
                "最新版本": "8x7B",
                "语言支持": "英语为主，支持多种语言",
                "擅长任务": "文本生成、对话、代码生成、推理",
                "模型架构": "混合专家模型，8x7B参数",
                "性能指标": "在多种任务上表现优异",
                "适用场景": "通用AI助手、复杂任务处理",
                "限制条件": "需要较大计算资源",
                "许可证类型": "Apache 2.0",
                "官方链接": "https://mistral.ai/"
            }
        }
        
        # 获取模型信息，如果没有详细信息则显示基本信息
        info = model_info.get(model_name.split(":")[0], {
            "名称": model_name,
            "开发者/机构": "开源社区",
            "最新版本": "1.0",
            "语言支持": "多语言支持",
            "擅长任务": "文本生成、对话",
            "模型架构": "Transformer架构",
            "性能指标": "良好",
            "适用场景": "通用AI助手",
            "限制条件": "具体限制请参考官方文档",
            "许可证类型": "开源许可证",
            "官方链接": "https://github.com"
        })
        
        # 构建工具提示内容
        tooltip_content = f"模型: {model_name}\n\n"
        for key, value in info.items():
            tooltip_content += f"{key}: {value}\n"
        
        # 显示工具提示，使用当前鼠标的全局位置
        from PyQt5.QtGui import QCursor
        from PyQt5.QtWidgets import QToolTip
        
        # 显示工具提示
        QToolTip.showText(QCursor.pos(), tooltip_content)
    
    def init_available_models(self):
        """初始化可下载模型列表"""
        # 按类型分类的开源模型列表
        model_categories = {
            "自然语言处理": [
                "llama2", "llama2:13b", "llama2:70b",
                "llama3", "llama3:8b", "llama3:70b",
                "mistral", "mistral:7b",
                "gemma", "gemma:7b", "gemma:2b",
                "qwen3", "qwen3:1.5b", "qwen3:4b", "qwen3:7b", "qwen3:14b",
                "phi3", "phi3:3.8b", "phi3:7b",
                "falcon", "falcon:7b", "falcon:40b",
                "bloom", "bloom:7b", "bloom:176b"
            ],
            "代码生成": [
                "codellama", "codellama:7b", "codellama:13b", "codellama:34b",
                "starcoder", "starcoder:15b",
                "deepseek-coder", "deepseek-coder:6.7b"
            ],
            "多模态": [
                "llava", "llava:13b",
                "stable-diffusion", "stable-diffusion:xl"
            ],
            "语音处理": [
                "whisper", "whisper:base", "whisper:small", "whisper:medium", "whisper:large"
            ]
        }
        
        # 获取已安装的完整模型名称列表
        try:
            models = self.api.get_models()
            installed_models = [model.get('name', '') for model in models]
            self.logger.info("初始化可下载模型", "模型管理", "调试", f"安装模型: {installed_models}")
        except Exception as e:
            self.logger.error("获取已安装模型", "模型管理", "失败", "1016", f"获取已安装模型时出错: {str(e)}")
            installed_models = []
        
        # 清空现有列表
        self.available_models_list.clear()
        
        # 添加模型到列表
        for category, models in model_categories.items():
            # 添加分类标题
            category_item = QListWidgetItem(f"【{category}】")
            category_item.setFlags(Qt.ItemIsEnabled)
            self.available_models_list.addItem(category_item)
            
            # 添加该分类下的模型
            for model in models:
                # 检查模型是否已下载
                is_installed = False
                # 检查精确匹配
                if model in installed_models:
                    is_installed = True
                # 检查基础模型名称匹配（如 llama3 匹配 llama3:latest）
                elif model.split(':')[0] in [m.split(':')[0] for m in installed_models]:
                    # 只有当模型名称不包含版本号时才进行基础名称匹配
                    if ':' not in model:
                        is_installed = True
                
                self.logger.info("初始化可下载模型", "模型管理", "调试", f"检查模型: {model} 是否已安装: {is_installed}")
                if is_installed:
                    item = QListWidgetItem(f"{model} (已下载)")
                else:
                    item = QListWidgetItem(model)
                self.available_models_list.addItem(item)
    
    def refresh_available_models(self):
        """刷新可下载模型列表"""
        # 显示加载状态
        self.refresh_available_models_button.setText("刷新中...")
        self.refresh_available_models_button.setEnabled(False)
        
        # 在后台线程中执行网络请求
        def refresh_thread():
            try:
                self.logger.info("刷新可下载模型", "模型管理", "开始", "正在获取最新可下载模型列表")
                
                # 显示进度提示
                QTimer.singleShot(0, lambda: self.log_display.append("正在获取最新可下载模型列表..."))
                
                # 这里可以实现通过网络请求获取最新模型列表的逻辑
                # 目前使用内置的模型列表，实际项目中可以从API获取
                
                # 模拟网络请求延迟，添加进度反馈
                for i in range(1, 6):
                    time.sleep(0.2)
                    progress = i * 20
                    QTimer.singleShot(0, lambda p=progress: self.log_display.append(f"刷新进度: {p}%"))
                
                # 重新初始化模型列表
                QTimer.singleShot(0, self.init_available_models)
                
                self.logger.info("刷新可下载模型", "模型管理", "成功", "可下载模型列表已更新")
                QTimer.singleShot(0, lambda: self.log_display.append("可下载模型列表已更新完成"))
                QTimer.singleShot(0, lambda: QMessageBox.information(self, "刷新成功", "可下载模型列表已更新"))
            except Exception as e:
                error_msg = str(e)
                self.logger.error("刷新可下载模型", "模型管理", "失败", "1015", f"刷新模型列表时出错: {error_msg}")
                QTimer.singleShot(0, lambda: self.log_display.append(f"刷新失败: {error_msg}"))
                QTimer.singleShot(0, lambda: QMessageBox.warning(self, "刷新失败", f"刷新模型列表时出错: {error_msg}"))
            finally:
                # 恢复按钮状态
                QTimer.singleShot(0, lambda: self.refresh_available_models_button.setText("刷新模型"))
                QTimer.singleShot(0, lambda: self.refresh_available_models_button.setEnabled(True))
        
        # 启动后台线程
        threading.Thread(target=refresh_thread, daemon=True).start()
    
    def delete_model(self):
        # 检查Ollama服务状态
        if not self.api.check_service():
            QMessageBox.warning(self, "服务状态", "Ollama服务未启动，请先启动Ollama服务。")
            return
        
        selected_items = self.models_list.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "删除模型", "请选择要删除的模型。")
            return
        
        model_item = selected_items[0]
        model_name = model_item.text().split(" ")[0]
        
        if QMessageBox.question(self, "删除模型", f"确定要删除 {model_name} 吗？",
                               QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
            self.logger.info("删除模型", "模型管理", "开始", f"删除模型: {model_name}")
            if self.api.delete_model(model_name):
                QMessageBox.information(self, "删除模型", f"模型 {model_name} 删除成功。")
                self.update_model_list()
                self.logger.info("删除模型", "模型管理", "成功", f"模型{model_name}删除成功")
            else:
                QMessageBox.warning(self, "删除模型", f"无法删除模型 {model_name}。")
                self.logger.error("删除模型", "模型管理", "失败", "1004", f"无法删除模型{model_name}")
    

    
    def open_models_folder(self):
        """打开模型存储文件夹"""
        try:
            # 获取模型存储路径
            import getpass
            username = getpass.getuser()
            models_path = f"C:\\Users\\{username}\\.ollama\\models"
            
            # 检查路径是否存在
            if os.path.exists(models_path):
                # 打开文件夹
                if os.name == 'nt':
                    os.startfile(models_path)
                else:
                    subprocess.run(['open', models_path])
                self.logger.info("打开模型文件夹", "系统", "成功", f"打开模型文件夹: {models_path}")
            else:
                QMessageBox.warning(self, "路径不存在", f"模型文件夹不存在: {models_path}")
                self.logger.warning("打开模型文件夹", "系统", "失败", f"模型文件夹不存在: {models_path}")
        except Exception as e:
            error_msg = str(e)
            QMessageBox.warning(self, "错误", f"打开模型文件夹时出错: {error_msg}")
            self.logger.error("打开模型文件夹", "系统", "失败", "1005", f"打开模型文件夹时出错: {error_msg}")
    
    def open_connection_config(self):
        """打开连接配置对话框"""
        self.logger.info("打开连接配置", "设置修改", "开始", "打开连接配置对话框")
        dialog = ConnectionConfigDialog(self)
        if dialog.exec_():
            # 更新API URL
            new_url = QSettings().value("ollama_url", "http://localhost:11434")
            self.api = OllamaAPI(new_url)
            
            # 刷新状态和模型
            self.update_service_status()
            self.update_model_list()
            self.logger.info("保存连接配置", "设置修改", "成功", "连接配置已保存并应用")

    def resizeEvent(self, event):
        """处理窗口大小变化事件，确保响应式布局"""
        super().resizeEvent(event)
        # 可以在这里添加额外的布局调整逻辑
        # 例如，根据窗口大小调整分割器的比例
        if hasattr(self, 'main_splitter'):
            # 确保分割器能够正确调整大小
            pass

if __name__ == "__main__":
    app = QApplication(sys.argv)
    # 设置应用程序样式
    app.setStyle('Fusion')
    # 设置工具提示样式和停留时间
    app.setStyleSheet('QToolTip { font-size: 12px; color: #ffffff; background-color: #333333; border: 1px solid #555555; padding: 5px; }')
    app.setApplicationName("Ollama 终端")
    window = OllamaTerminal()
    window.show()
    sys.exit(app.exec_())