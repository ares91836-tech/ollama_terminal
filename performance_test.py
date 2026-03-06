import time
import threading
import psutil
import os

class PerformanceMonitor:
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.start_time = None
        self.start_memory = None
        self.start_cpu = None
        
    def start(self):
        self.start_time = time.time()
        self.start_memory = self.process.memory_info().rss / 1024 / 1024  # MB
        self.start_cpu = self.process.cpu_percent(interval=0.1)
        print(f"性能监控开始 - 内存: {self.start_memory:.2f}MB, CPU: {self.start_cpu:.2f}%")
        
    def stop(self):
        if self.start_time is None:
            return
        
        end_time = time.time()
        end_memory = self.process.memory_info().rss / 1024 / 1024  # MB
        end_cpu = self.process.cpu_percent(interval=0.1)
        
        elapsed_time = end_time - self.start_time
        memory_used = end_memory - self.start_memory
        cpu_diff = end_cpu - self.start_cpu
        
        print(f"性能监控结束 - 用时: {elapsed_time:.2f}s, 内存变化: {memory_used:.2f}MB, CPU变化: {cpu_diff:.2f}%")
        return {
            'time': elapsed_time,
            'memory': memory_used,
            'cpu': cpu_diff
        }

def test_network_requests():
    """测试网络请求性能"""
    import requests
    monitor = PerformanceMonitor()
    monitor.start()
    
    try:
        for i in range(5):
            response = requests.get("http://localhost:11434/api/tags", timeout=2)
            print(f"请求 {i+1}: {response.status_code}")
    except Exception as e:
        print(f"网络请求错误: {e}")
    
    result = monitor.stop()
    return result

def test_ui_updates():
    """测试UI更新性能"""
    from PyQt5.QtWidgets import QApplication, QTextEdit
    import sys
    
    app = QApplication(sys.argv)
    text_edit = QTextEdit()
    
    monitor = PerformanceMonitor()
    monitor.start()
    
    for i in range(1000):
        text_edit.append(f"测试UI更新 {i+1}")
    
    result = monitor.stop()
    return result

def test_model_info_loading():
    """测试模型信息加载性能"""
    monitor = PerformanceMonitor()
    monitor.start()
    
    # 模拟加载模型信息
    model_info = {
        "llama2": {
            "名称": "Llama 2",
            "开发者/机构": "Meta",
            "最新版本": "2.0",
            "语言支持": "多语言",
            "擅长任务": "文本生成、对话、知识问答",
            "模型架构": "Transformer架构",
            "性能指标": "在多种基准测试中表现优异",
            "适用场景": "通用AI助手、内容创作、研究",
            "限制条件": "需要一定的计算资源",
            "许可证类型": "Apache 2.0",
            "官方链接": "https://ai.meta.com/llama/"
        }
    }
    
    # 模拟处理大量模型信息
    for i in range(100):
        models = {f"model_{i}": model_info["llama2"] for i in range(50)}
    
    result = monitor.stop()
    return result

def run_all_tests():
    """运行所有性能测试"""
    print("=== 网络请求性能测试 ===")
    network_result = test_network_requests()
    
    print("\n=== UI更新性能测试 ===")
    ui_result = test_ui_updates()
    
    print("\n=== 模型信息加载性能测试 ===")
    model_result = test_model_info_loading()
    
    print("\n=== 性能测试总结 ===")
    print(f"网络请求: {network_result}")
    print(f"UI更新: {ui_result}")
    print(f"模型信息加载: {model_result}")

if __name__ == "__main__":
    run_all_tests()
