import sys
import os
import json
import warnings
from core.document_parser import RAGFlowPaperParser
from core.hybrid_retriever import HybridRetrieverEngine

# 禁用冗余警告输出
warnings.filterwarnings("ignore")

# 设置工作目录
WORKING_DIR = r"D:\rag-agent"
os.chdir(WORKING_DIR)

def save_catalog(paper_id: str, filename: str):
    """持久化文献目录映射关系。"""
    cat_file = "paper_catalog.json"
    cat = {}
    if os.path.exists(cat_file):
        try:
            with open(cat_file, "r", encoding="utf-8") as f:
                cat = json.load(f)
        except Exception:
            pass
    
    cat[paper_id] = filename
    with open(cat_file, "w", encoding="utf-8") as f:
        json.dump(cat, f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    # 校验命令行参数完整性
    if len(sys.argv) < 3:
        print("[Error] 缺少必要参数。用法: python ingest_standalone.py <pdf_path> <paper_id>")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    paper_id = sys.argv[2]
    
    print("-" * 50)
    print(f"[Status] RAGAgent 独立入库引擎已启动")
    print(f"[Status] 目标文献: {os.path.basename(pdf_path)}")
    print(f"[Status] 分配标识: {paper_id}")
    print("-" * 50 + "\n")
    
    try:
        # 初始化解析与检索组件
        parser = RAGFlowPaperParser()
        retriever = HybridRetrieverEngine()
        
        print(f"[Parser] 正在调用 MinerU 引擎执行深度版面分析...")
        print(f"[Status] 进程运行中，请在当前终端观察解析进度...\n")
        
        # 执行 PDF 解析
        chunks = parser.parse_pdf(pdf_path, paper_id)
        
        # 执行向量化入库
        print(f"\n[Ingest] 解析完成。共生成 {len(chunks)} 个语义片段，正在同步至 Qdrant 向量库...")
        retriever.ingest_documents(chunks)
        
        # 更新文献目录
        save_catalog(paper_id, os.path.basename(pdf_path))
        
        print("\n[Status] 入库流程已成功结束。系统已同步目标文献知识。")
        
    except Exception as e:
        print(f"\n[Error] 任务执行过程中发生异常: {e}")
    
    print("\n[Status] 控制台任务已完成。")
    os.system("pause")