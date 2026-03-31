import os
import json
from modelscope import snapshot_download

def main():
    """同步模型权重并自动化生成核心配置文件。"""

    # 设定本地权重存储基路径
    base_dir = r"D:\rag-agent\MinerU_Models"
    
    print("[Status] 正在同步 pdf-extract-kit 权重资源...")
    snapshot_download('opendatalab/pdf-extract-kit', local_dir=base_dir)
    
    # 规范化模型资源目录路径
    models_dir = os.path.join(base_dir, "models").replace("\\", "/")

    print("[Config] 正在初始化系统配置文件: magic-pdf.json")
    config_path = os.path.join(os.path.expanduser("~"), "magic-pdf.json")

    config = {
        "models-dir": models_dir,
        "device-mode": "cuda",
        "table-config": {
            "model": "struct_eqtable",
            "enable": True,
            "max_time": 400
        }
    }

    try:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4, ensure_ascii=False)

        print(f"[Status] 模型权重部署路径: {models_dir}")
        print(f"[Status] 环境配置初始化完成: {config_path}")
    except Exception as e:
        print(f"[Error] 配置文件写入异常: {e}")

if __name__ == "__main__":
    main()