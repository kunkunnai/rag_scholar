import os
from core.document_parser import RAGFlowPaperParser
from core.hybrid_retriever import HybridRetrieverEngine

def main():
    """执行单篇文献的结构化解析与向量化入库流程。"""
    pdf_path = "test.pdf" 
    if not os.path.exists(pdf_path):
        print(f"[Error] 未能在项目根目录下定位目标文件: {pdf_path}")
        return
        
    print("[Status] 启动文献知识入库流程...")

    # 初始化解析器与检索引擎
    parser = RAGFlowPaperParser()
    retriever = HybridRetrieverEngine()

    print("[Parser] 正在执行 PDF 结构化解析（集成 GPU 版面分析与 VLM 视觉处理）...")
    try:
        # 调用解析接口，系统将在底层自动执行图像裁剪与 Markdown 格式转换
        docs = parser.parse_pdf(pdf_path, paper_id="Paper_Test_001")
        print(f"[Status] 解析完成。共生成 {len(docs)} 个结构化语义片段。")
    except Exception as e:
        print(f"[Error] 解析阶段发生异常: {e}")
        return

    print("[Ingest] 正在构建 BM25 索引并同步至 Qdrant 向量数据库...")
    retriever.ingest_documents(docs)
    
    print("[Status] 文献入库流程已结束。系统已完成图表数据的语义索引构建。")

if __name__ == "__main__":
    main()