import queue
import re
import threading
import time
import uuid
from typing import List

import streamlit as st
from langchain_core.messages import HumanMessage

from core.multi_agent_core import ScholarWorkflow

st.set_page_config(page_title="ScholarRAG", page_icon="📚", layout="wide")

st.markdown(
    """
<style>
#MainMenu, footer, header {visibility: hidden;}
.stDeployButton {display: none;}

:root {
    --bg: #f7f8fa;
    --panel: #ffffff;
    --border: #e6e8ec;
    --text: #1f2937;
    --muted: #6b7280;
}

html, body, [class*="css"] {
    font-family: "Noto Sans SC", "Microsoft YaHei", "PingFang SC", sans-serif;
    color: var(--text);
}

.stApp {
    background: var(--bg);
}

.block-container {
    max-width: 980px;
    padding-top: 1.4rem;
    padding-bottom: 1.2rem;
}

.app-title {
    font-size: 1.5rem;
    font-weight: 700;
    margin-bottom: 0.2rem;
}

.app-subtitle {
    color: var(--muted);
    font-size: 0.92rem;
    margin-bottom: 1rem;
}

.stChatMessage {
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--panel);
    padding: 0.2rem 0.2rem;
}

.status-note {
    color: var(--muted);
    font-size: 0.86rem;
    margin-top: 0.2rem;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_agent_bundle():
    workflow = ScholarWorkflow()
    return workflow, workflow.build_graph()


def init_state():
    if "agent_system" not in st.session_state or "workflow" not in st.session_state:
        workflow, graph = get_agent_bundle()
        st.session_state.workflow = workflow
        st.session_state.agent_system = graph

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())


def reset_conversation():
    st.session_state.chat_history = []
    st.session_state.thread_id = str(uuid.uuid4())


def clean_agent_reply(raw_text: str) -> str:
    if not raw_text:
        return ""

    text = str(raw_text).strip()
    text = re.sub(r"\[.*?Result\]:\s*\n*", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def should_show_long_task_progress(user_input: str) -> bool:
    text = (user_input or "").strip()
    if not text:
        return False

    lower = text.lower()
    has_pdf_path = bool(re.search(r"[A-Za-z]:\\[^\s\"'<>|?*]+\.pdf", text))
    has_url = "http://" in lower or "https://" in lower
    has_ingest_like = any(k in text for k in ["入库", "导入", "下载"]) or any(
        k in lower for k in ["ingest", "download", "import"]
    )
    has_summary_like = any(k in text for k in ["讲啥", "讲什么", "总结", "概述", "大概讲"]) or any(
        k in lower for k in ["summary", "summarize", "what is this paper about", "tell me what this paper is about"]
    )

    # Only show progress for operations likely to trigger parsing/VLM long-running stages.
    return has_ingest_like and (has_pdf_path or has_url) or (has_summary_like and has_url)


def run_agent_stream(user_input: str) -> str:
    inputs = {"messages": [HumanMessage(content=user_input)]}
    config = {
        "configurable": {"thread_id": st.session_state.thread_id},
        "recursion_limit": 20,
    }

    response_placeholder = st.empty()
    show_progress = should_show_long_task_progress(user_input)
    progress_placeholder = st.empty() if show_progress else None
    status_placeholder = st.empty() if show_progress else None

    collected_replies: List[str] = []
    seen = set()
    workflow = st.session_state.workflow
    agent_graph = st.session_state.agent_system
    workflow.reset_runtime_progress()

    event_q: queue.Queue = queue.Queue()

    def _worker_run():
        try:
            for event in agent_graph.stream(inputs, config):
                event_q.put(("event", event))
            event_q.put(("done", None))
        except Exception as exc:
            event_q.put(("error", exc))

    worker = threading.Thread(target=_worker_run, daemon=True)
    worker.start()
    start_ts = time.time()

    while True:
        try:
            kind, payload = event_q.get(timeout=0.4)
        except queue.Empty:
            if show_progress:
                elapsed = time.time() - start_ts
                p = workflow.get_runtime_progress()
                ratio = float(p.get("ratio", 0.0) or 0.0)
                if ratio <= 0:
                    ratio = min(elapsed / 180.0, 0.95)
                progress_placeholder.progress(max(0.01, min(0.99, ratio)))
                stage = str(p.get("stage", "running"))
                msg = str(p.get("message", ""))
                status_placeholder.caption(f"处理中：{stage} {msg}（{elapsed:.1f}s）")
            continue

        if kind == "error":
            raise payload

        if kind == "done":
            if show_progress:
                progress_placeholder.progress(1.0)
                p = workflow.get_runtime_progress()
                stage = str(p.get("stage", "done"))
                if stage.endswith("_failed"):
                    status_placeholder.caption("任务失败")
                elif stage.endswith("_with_errors"):
                    status_placeholder.caption("任务结束（部分失败）")
                else:
                    status_placeholder.caption("任务已完成")
            break

        event = payload
        for node_name, node_state in event.items():
            if node_name == "Supervisor":
                continue

            messages = node_state.get("messages", []) if isinstance(node_state, dict) else []
            if not messages:
                continue

            raw_reply = getattr(messages[-1], "content", "")
            clean_reply = clean_agent_reply(raw_reply)
            if not clean_reply:
                continue

            dedupe_key = f"{node_name}:{clean_reply}"
            if dedupe_key in seen:
                continue

            seen.add(dedupe_key)
            collected_replies.append(clean_reply)
            response_placeholder.markdown("\n\n".join(collected_replies))

    return "\n\n".join(collected_replies).strip()


def render_header():
    st.markdown('<div class="app-title">ScholarRAG 学术问答</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">基于本地知识库与多智能体流程的文献检索与问答</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1])
    with col_left:
        if st.button("新建会话", use_container_width=True):
            reset_conversation()
            st.rerun()
    with col_right:
        if st.button("清空记录", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    st.markdown(
        f'<div class="status-note">会话 ID: `{st.session_state.thread_id[:8]}` | 历史消息: {len(st.session_state.chat_history)}</div>',
        unsafe_allow_html=True,
    )


def render_history():
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])


def main():
    init_state()
    render_header()
    render_history()

    user_input = st.chat_input("请输入问题，例如：总结这篇论文的方法与实验结论")
    if not user_input:
        return

    user_input = user_input.strip()
    if not user_input:
        return

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        try:
            final_response = run_agent_stream(user_input)
            if not final_response:
                final_response = "任务执行完成，但未返回可展示内容。"
                st.markdown(final_response)
        except Exception as exc:
            final_response = f"系统运行异常：{exc}"
            st.error(final_response)

    st.session_state.chat_history.append({"role": "assistant", "content": final_response})

    max_history = 120
    if len(st.session_state.chat_history) > max_history:
        st.session_state.chat_history = st.session_state.chat_history[-max_history:]


if __name__ == "__main__":
    main()
