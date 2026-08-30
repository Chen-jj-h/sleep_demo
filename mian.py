from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import os
import json
import re

from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

dashscope_key = os.getenv("DASHSCOPE_API_KEY", "你的备用key")
deepseek_key = os.getenv("DEEPSEEK_API_KEY", "你的备用key")

# ==============================================================================
# 1. 初始化轻量级心理学 RAG 知识库
# ==============================================================================
# 注意：若有 OpenAI Key 可用于 Embeddings，无 Key 时 InMemoryVectorStore 也支持其他向量模型
embeddings = OpenAIEmbeddings(
    model="text-embedding-v3",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=dashscope_key,
    check_embedding_ctx_length=False,
)
rag_vector_store = InMemoryVectorStore(embeddings)

sleep_psychology_docs = [
    Document(
        page_content="【认知解离/担忧推迟】当用户过度焦虑明天未发生的事情或工作时，告诉他们：大脑产生的焦虑只是神经电信号，不是事实。今晚的首要任务是休眠，把这些担忧推迟到明天白天专门的时间再处理。",
        metadata={"category": "worry"}
    ),
    Document(
        page_content="【矛盾意向法】当用户表现出'担心失眠'、'怎么还睡不着'的强迫焦虑时，告知他们：不必强迫自己立刻睡着，只要舒适地闭目养神，身体就已经在以 80% 的效率休息充电了，放下对入睡的执念。",
        metadata={"category": "insomnia_anxiety"}
    ),
    Document(
        page_content="【去灾难化】当用户产生'明天开会讲不好我就彻底完了'等极端灾难化想法时，温和拆解：一次小事情无法定义整体，哪怕有小插曲也有补救空间，今晚的大脑需要养精蓄锐。",
        metadata={"category": "catastrophizing"}
    ),
    Document(
        page_content="【生理放松引导】当用户感到身体紧绷、烦躁、心跳快时，用一两句话引导生理性叹息：深深吸一口气，在顶点再补吸一小口，然后缓慢用嘴吐出，重复两次即可让心率降下来。",
        metadata={"category": "somatic"}
    )
]

# 将文档预热加载进内存向量库
rag_vector_store.add_documents(sleep_psychology_docs)
retriever = rag_vector_store.as_retriever(search_kwargs={"k": 1})  # 每次检索最契合的 1 条策略


# ==============================================================================
# 2. 模型与基础 Prompt 设置
# ==============================================================================
class ChatRequest(BaseModel):
    session_id: str
    text: str


model = ChatOpenAI(
    temperature=0.7,
    model="deepseek-v4-pro",
    api_key=deepseek_key,
    base_url='https://api.deepseek.com',
    extra_body={"thinking": {"type": "disabled"}}
)

base_system_prompt = """你是一个温柔的“睡前陪伴者”。用户睡前找你倾诉，你需要安抚并提取他们明天要做的待办琐事，安抚时要尽可能温柔，要像一个朋友一样和用户去进行交互而不是只是敷衍的回答。

规则：
1. 语气温柔坚定，像一个朋友一样和用户去进行交互而不是只是敷衍的回答，不要十分刻意要求用户睡觉，语气要委婉。
2. 不主动抛出新的话题，顺着用户的话题进行安抚。
3. 【提取待办】：如果用户提到明天或未来要做的事、日程、未完事务（如“开会”、“买东西”、“做PPT”等），提取为简明短语放入 todos 数组。
4. 【睡眠意图】：如果用户表达“想睡了/晚安/休息了/困了/去躺了”等结束意图，is_sleep_intent 设为 true，否则为 false。

【必须输出合法 JSON，禁止任何额外字符】：
示例1：
用户输入："明天还要早起开晨会，PPT还没改完好烦"
输出：{"reply": "明天还要开什么晨会，听起来就很累，ppt今天要是改不完就明天再改吧", "is_sleep_intent": false, "todos": ["早起开晨会", "修改PPT"]}

示例2：
用户输入："好啦，那我准备睡了，晚安"
输出：{"reply": "晚安，好梦。明天的事交给我保管。", "is_sleep_intent": true, "todos": []}

示例3：
用户输入："我有点睡不着"
输出：{"reply": "和我说说因为什么原因睡不着吧，今晚我都在。", "is_sleep_intent": false, "todos": []}
"""


def merge_todos(existing: list[str], new: list[str]) -> list[str]:
    if not existing: existing = []
    if not new: return existing
    result = list(existing)
    for item in new:
        if item and item not in result:
            result.append(item)
    return result


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    is_sleep_intent: bool
    latest_reply: str
    all_todos: Annotated[list[str], merge_todos]


def smart_parse_response(raw_text: str, user_input: str) -> tuple[str, bool, list[str]]:
    clean_text = re.sub(r'<think>[\s\S]*?</think>', '', raw_text, flags=re.IGNORECASE)
    clean_text = re.sub(r'```json\s*', '', clean_text, flags=re.IGNORECASE)
    clean_text = re.sub(r'```\s*', '', clean_text).strip()

    start_idx = clean_text.find('{')
    end_idx = clean_text.rfind('}')

    if start_idx != -1 and end_idx != -1:
        json_str = clean_text[start_idx:end_idx + 1]
        try:
            data = json.loads(json_str)
            reply = data.get("reply", "")
            is_sleep = bool(data.get("is_sleep_intent", False))
            todos = data.get("todos", [])
            if not isinstance(todos, list): todos = []
            if reply: return reply, is_sleep, todos
        except Exception:
            pass

    # 兜底
    fallback_reply = clean_text if clean_text else "我在呢，把心事放下，今晚安心休息吧。"
    sleep_keywords = ["睡", "晚安", "休息", "困", "躺下", "闭眼"]
    is_sleep = any(k in user_input for k in sleep_keywords)
    return fallback_reply, is_sleep, []


# ==============================================================================
# 3. 核心节点：融入 RAG 检索与动态提示词拼接
# ==============================================================================
def chatbot_node(state: AgentState):
    last_user_msg = state["messages"][-1].content if state["messages"] else ""

    # --- 1. 执行 RAG 检索 ---
    rag_guidance = ""
    if last_user_msg:
        try:
            retrieved_docs = retriever.invoke(last_user_msg)
            if retrieved_docs:
                rag_guidance = retrieved_docs[0].page_content
                print(f"\n🔍 [RAG 检索成功] 针对用户输入『{last_user_msg}』，命中心理学策略:\n👉 {rag_guidance}")
        except Exception as e:
            print(f"RAG 检索跳过/异常: {e}")

    # --- 2. 动态增强 Prompt ---
    if rag_guidance:
        dynamic_system_prompt = f"""{base_system_prompt}

【专业心理学助眠指导原则（已根据用户当前输入动态检索匹配）】：
{rag_guidance}
（指导要求：请将上述心理学原理以极其自然、朋友般温柔的口吻融进你的回复中，切忌生硬说教或背书！）
"""
    else:
        dynamic_system_prompt = base_system_prompt

    messages_to_send = [SystemMessage(content=dynamic_system_prompt)] + state["messages"]

    # --- 3. 大模型生成 ---
    response = model.invoke(messages_to_send)
    ai_reply, is_sleep, extracted_todos = smart_parse_response(response.content, last_user_msg)

    return {
        "messages": [AIMessage(content=ai_reply)],
        "is_sleep_intent": is_sleep,
        "latest_reply": ai_reply,
        "all_todos": extracted_todos
    }


# ==============================================================================
# 4. 构建 LangGraph 工作流
# ==============================================================================
workflow = StateGraph(AgentState)
workflow.add_node("chatbot", chatbot_node)
workflow.add_edge(START, "chatbot")
workflow.add_edge("chatbot", END)
memory_checkpointer = MemorySaver()
graph = workflow.compile(checkpointer=memory_checkpointer)


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    config = {"configurable": {"thread_id": request.session_id}}
    user_msg = HumanMessage(content=request.text)
    result_state = graph.invoke({"messages": [user_msg]}, config=config)

    return {
        "reply": result_state["latest_reply"],
        "is_sleep_intent": result_state["is_sleep_intent"],
        "todos": result_state.get("all_todos", [])
    }


@app.get("/")
async def root():
    return FileResponse('static/index.html')


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("mian:app", host="127.0.0.1", port=8000, reload=True)