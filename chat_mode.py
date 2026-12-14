# MODULE 1: prompt template + structured output + conversation history
import json
import re
import streamlit as st
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from config import get_llm

MAX_HISTORY_MESSAGES = 6


class Reply(BaseModel):
    answer: str = Field(description="Clear, simple answer to the user")
    topic: str = Field(description="The topic in 1-3 words")
    follow_up: str = Field(description="One follow-up question the user could ask")


parser = PydanticOutputParser(pydantic_object=Reply)

short_format_instructions = (
    'Return ONLY a JSON object with keys "answer", "topic" (1-3 words), and "follow_up". '
    'Example: {"answer": "...", "topic": "...", "follow_up": "..."}'
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are Sudharma's Chatbot, a helpful assistant. Keep answers brief and simple.\n"
        "{format_instructions}",
    ),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
]).partial(format_instructions=short_format_instructions)


def _parse_once(raw_text: str) -> Reply:
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return parser.parse(text)
    except Exception:
        data = json.loads(text)
        return Reply(
            answer=str(data.get("answer", text)),
            topic=str(data.get("topic", "General")),
            follow_up=str(data.get("follow_up", "")),
        )


def show(messages):
    for m in messages:
        if isinstance(m, HumanMessage):
            st.chat_message("user").write(m.content)
        else:
            with st.chat_message("assistant"):
                st.write(m.content)
                topic = m.additional_kwargs.get("topic", "General")
                follow_up = m.additional_kwargs.get("follow_up", "")
                caption_parts = [f"Topic: {topic}"]
                if follow_up:
                    caption_parts.append(f"Try asking: {follow_up}")
                st.caption("  |  ".join(caption_parts))


def run():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    show(st.session_state.chat_history)

    question = st.chat_input("Ask Sudharma's Chatbot")
    if question:
        st.chat_message("user").write(question)

        recent_history = st.session_state.chat_history[-MAX_HISTORY_MESSAGES:]
        raw_chain = prompt | get_llm() | StrOutputParser()

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    raw_text = raw_chain.invoke({
                        "history": recent_history,
                        "question": question,
                    })
                except Exception as e:
                    st.error(f"Error generating reply: {e}")
                    return

                try:
                    reply = _parse_once(raw_text)
                except Exception:
                    reply = Reply(
                        answer=raw_text.strip() or "I couldn't generate a response for that.",
                        topic="General",
                        follow_up="",
                    )

        st.session_state.chat_history.append(HumanMessage(question))
        st.session_state.chat_history.append(
            AIMessage(
                reply.answer,
                additional_kwargs={"topic": reply.topic, "follow_up": reply.follow_up},
            )
        )
        st.rerun()