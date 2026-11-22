# MODULE 3: agent that picks and runs tools
import streamlit as st
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from config import get_llm
from tools import TOOLS

SYSTEM = ("You are Sudharma's Chatbot. Use tools when needed. "
          "If a tool fails, tell the user what went wrong.")


def show(messages):
    for m in messages:
        if isinstance(m, HumanMessage):
            st.chat_message("user").write(m.content)
        elif isinstance(m, AIMessage) and m.tool_calls:      # agent decided to use a tool
            for call in m.tool_calls:
                st.chat_message("assistant").caption(f"🔧 Using {call['name']} with {call['args']}")
        elif isinstance(m, ToolMessage):                     # tool result
            st.caption(f"Result: {m.content}")
        elif isinstance(m, AIMessage) and m.text:            # final answer
            st.chat_message("assistant").write(m.text)


def run():
    if "agent_history" not in st.session_state:
        st.session_state.agent_history = []  # agent memory: all past messages

    show(st.session_state.agent_history)

    question = st.chat_input("Ask something (math, weather, date, Wikipedia)")
    if question:
        st.chat_message("user").write(question)  # show the question immediately

        agent = create_agent(get_llm(), TOOLS, system_prompt=SYSTEM)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # The agent loop: think -> call tool -> read result -> think -> answer
                    result = agent.invoke({"messages": st.session_state.agent_history + [HumanMessage(question)]})
                except Exception as e:
                    st.error(f"Error: {e}")
                    return

        st.session_state.agent_history = result["messages"]
        st.rerun()  # redraw the page from the saved history