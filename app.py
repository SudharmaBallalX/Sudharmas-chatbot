# Main file. Run with:  streamlit run app.py
import streamlit as st
import chat_mode, rag_mode, agent_mode

st.set_page_config(page_title="Sudharma's Chatbot", page_icon="✨")

# Gemini-style gradient title
st.markdown("""
<style>
.title {font-size: 2.4rem; font-weight: 600;
        background: linear-gradient(90deg, #4285f4, #9b72cb, #d96570);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ✨ Sudharma's Chatbot")
    mode = st.radio("Mode", ["💬 Chat", "📄 PDF Q&A", "🤖 Agent"])
    if st.button("➕ New chat"):
        st.session_state.clear()
        st.rerun()

st.markdown('<div class="title">Hello, Sudharma</div>', unsafe_allow_html=True)
st.caption("How can I help you today?")

if mode == "💬 Chat":
    chat_mode.run()
elif mode == "📄 PDF Q&A":
    rag_mode.run()
else:
    agent_mode.run()
