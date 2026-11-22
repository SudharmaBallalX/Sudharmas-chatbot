# MODULE 1: prompt template + structured output + conversation history
import streamlit as st
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from config import get_llm


# Structured output: the model must return these 3 fields
class Reply(BaseModel):
    answer: str = Field(description="Clear, simple answer to the user")
    topic: str = Field(description="The topic in 1-3 words")
    follow_up: str = Field(description="One follow-up question the user could ask")


# Prompt template: system rule + past messages + new question
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are Sudharma's Chatbot, a friendly assistant. Keep answers simple."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])


def show(messages):
    for m in messages:
        if isinstance(m, HumanMessage):
            st.chat_message("user").write(m.content)
        else:
            with st.chat_message("assistant"):
                st.write(m.content)
                st.caption(f"Topic: {m.additional_kwargs['topic']}  |  Try asking: {m.additional_kwargs['follow_up']}")


def run():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []  # conversation history

    show(st.session_state.chat_history)

    question = st.chat_input("Ask Sudharma's Chatbot")
    if question:
        st.chat_message("user").write(question)  # show the question immediately

        # chain = prompt -> model (with structured output)
        chain = prompt | get_llm().with_structured_output(Reply)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    reply = chain.invoke({"history": st.session_state.chat_history, "question": question})
                except Exception as e:
                    st.error(f"Error: {e}")
                    return

        st.session_state.chat_history.append(HumanMessage(question))
        st.session_state.chat_history.append(
            AIMessage(reply.answer, additional_kwargs={"topic": reply.topic, "follow_up": reply.follow_up})
        )
        st.rerun()  # redraw the page from the saved history