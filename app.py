import streamlit as st
from rag import answer, NOT_FOUND

st.title("Ask the document")
st.caption("Runs on this computer. Your questions are not sent to any cloud service.")

question = st.chat_input("Ask a question about the document")
if question:
    st.chat_message("user").write(question)
    with st.spinner("Searching and answering"):
        text, passages, seconds = answer(question)
    with st.chat_message("assistant"):
        st.write(text)
        st.caption(f"{seconds:.1f} seconds")
        label = "Closest passages searched" if NOT_FOUND in text else "Passages used"
        st.subheader(label)
        for page, passage in passages:
            with st.expander(f"PDF page {page}"):
                st.text(passage)
