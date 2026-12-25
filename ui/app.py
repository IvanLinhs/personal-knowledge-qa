import os
from pathlib import Path
import requests
import streamlit as st

API = os.getenv("KB_API", "http://127.0.0.1:8071")
SAMPLE = Path(__file__).resolve().parents[1] / "examples/blender/展台项目.md"
st.set_page_config(page_title="个人知识库", layout="centered")


def call(method, path, **kwargs):
    try:
        response = requests.request(method, API + path, timeout=150, **kwargs)
        if not response.ok:
            st.error(response.json().get("detail", "请求失败"))
            st.stop()
        return response.json()
    except (requests.RequestException, ValueError):
        st.error("无法访问知识库服务，请检查服务是否运行后重试。")
        st.stop()


libs = {item["id"]: item["name"] for item in call("GET", "/libraries")}
with st.sidebar:
    st.header("知识库")
    with st.form("new_library"):
        name = st.text_input("新库名称", placeholder="例如 Blender")
        if st.form_submit_button("创建知识库") and name.strip():
            st.session_state.selected = call("POST", "/libraries", json={"name": name})["id"]
            st.rerun()
    if libs:
        lib = st.selectbox("当前知识库", libs.keys(), format_func=libs.get, key="selected")
    status = call("GET", "/status")
    st.caption(status["mode"] + " · " + status["database"])

if not libs:
    st.title("个人知识库")
    st.info("在左侧创建第一个知识库，或载入 Blender 示例。")
    if st.button("载入 Blender 示例"):
        lib = call("POST", "/libraries", json={"name": "Blender 示例"})["id"]
        call("POST", f"/libraries/{lib}/documents", files={"file": (SAMPLE.name, SAMPLE.read_bytes())})
        st.session_state.selected = lib
        st.rerun()
    st.stop()

st.title(libs[lib])
base = f"/libraries/{lib}"
qa, documents = st.tabs(["问答", "资料"])
with documents:
    file = st.file_uploader("Markdown、PDF、HTML 或 HTML ZIP（ZIP 最大 512 MB）· 同名更新版本", type=["md","pdf","html","htm","zip"], key="upload_"+lib)
    if st.button("导入资料", disabled=file is None):
        result = call("POST", base+"/documents", files={"file": (file.name, file.getvalue())})
        st.session_state.pop("answer_"+lib, None)
        st.success(f"可查询 · {result['chunks']} 个片段")
    for item in call("GET", base+"/documents"):
        title, actions = st.columns([4, 1])
        title.text(item["name"])
        with actions.popover("删除"):
            st.text(f"永久删除 {item['name']} 及其所有版本？")
            if st.button("确认删除", key="delete_"+item["id"]):
                call("DELETE", base+"/documents/"+item["id"])
                st.session_state.pop("answer_"+lib, None)
                st.rerun()
with qa:
    with st.form("ask_"+lib):
        question = st.text_input("向当前知识库提问", placeholder="展台模型最终交付目录是什么？")
        submitted = st.form_submit_button("查询")
    if submitted and question.strip():
        st.session_state["answer_"+lib] = call("POST", base+"/questions", json={"question": question})
    result = st.session_state.get("answer_"+lib)
    if result:
        st.write(result["answer"])
        for ref in result["sources"]:
            with st.expander(f"{ref['name']} · {ref['heading']} · 第 {ref['position']} 段"):
                st.text(ref["body"])
                st.caption("资料版本 " + ref["version"][:8])
