import time

import streamlit as st
from agent.react_agent import ReactAgent

#标题
st.title("扫地机器人智能客服")
st.divider()

if "agent" not in st.session_state:
    st.session_state["agent"] = ReactAgent()

if "message" not in st.session_state:
    st.session_state["message"] = []

for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

#用户交互部分
prompt=st.chat_input()
if prompt:
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role":"user","content":prompt})

    res_cache=[]
    with st.spinner("AI客服思考中....."):
        res_stream=st.session_state["agent"].execute_stream(prompt)#generator

        def capture_res(generator,cache_list):

            for chunk in generator:
                cache_list.append(chunk)
                for char in chunk:
                    time.sleep(0.01)
                    yield char
        
        st.chat_message("assistant").write_stream(capture_res(res_stream,res_cache))
        st.session_state["message"].append({"role":"assistant","content":res_cache[-1]})
        st.rerun()




