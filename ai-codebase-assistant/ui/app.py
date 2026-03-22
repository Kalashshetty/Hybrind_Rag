from __future__ import annotations

import os
import requests
import streamlit as st

API_URL = os.environ.get("ACA_API_URL", "http://127.0.0.1:8000")


st.title("AI Codebase Assistant")

repo_url = st.text_input("GitHub repo URL")
if st.button("Index repository"):
    if not repo_url:
        st.error("Please paste a GitHub repo URL")
    else:
        with st.spinner("Cloning and indexing..."):
            r = requests.post(f"{API_URL}/load_repo", json={"repo_url": repo_url})
            if r.ok:
                data = r.json()
                st.success(f"Indexed: {data.get('repo_name')}")
                st.session_state["repo_name"] = data.get("repo_name")
            else:
                st.error(f"Error: {r.text}")

if "repo_name" in st.session_state:
    st.write(f"Indexed repo: {st.session_state['repo_name']}")
    q = st.text_input("Ask a question about the codebase")
    if st.button("Ask"):
        if not q:
            st.error("Please enter a question")
        else:
            with st.spinner("Querying assistant..."):
                payload = {"repo_name": st.session_state["repo_name"], "question": q}
                r = requests.post(f"{API_URL}/ask_question", json=payload)
                if r.ok:
                    data = r.json()
                    st.subheader("Answer")
                    st.write(data.get("answer"))
                    st.subheader("References")
                    for h in data.get("hits", []):
                        meta = h.get("metadata", {})
                        st.markdown(f"- **{meta.get('file_path')}** `{meta.get('name')}`")
                        st.code(h.get("text")[:1000], language=meta.get("lang", "python"))
                else:
                    st.error(f"Error: {r.text}")
