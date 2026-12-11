import streamlit as st
import pandas as pd
from pathlib import Path
from src.nlp_engine import (
    load_tickets, train_embeddings, nearest_words, analogy,
    similar_tickets, analyze_with_huggingface, predict_category,
    embedding_plot, train_category_model
)

st.set_page_config(page_title="Helpdesk NLP Intelligence", page_icon="🛠️", layout="wide")
st.title("🛠️ Helpdesk Ticket Intelligence")
st.caption("An end-to-end NLP mini product for software and IT support teams")

DATA_PATH = Path("data/helpdesk_tickets.csv")
tickets = load_tickets(DATA_PATH)
emb = train_embeddings(tickets["ticket_text"].tolist())
category_model = train_category_model(tickets)

with st.sidebar:
    st.header("Demo controls")
    st.write(f"**Knowledge base:** {len(tickets)} sample tickets")
    st.write("Embeddings are trained from the included ticket corpus when the app starts.")
    st.info("For the Hugging Face tab, install the requirements and allow the model to download on first use.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Submit a ticket", "Similar tickets", "Word embeddings", "POS & NER", "Team dashboard"
])

with tab1:
    st.subheader("Create a support ticket")
    with st.form("ticket_form"):
        title = st.text_input("Short title", placeholder="VPN disconnects during video calls")
        description = st.text_area("Describe the issue", placeholder="I can connect to the VPN, but it disconnects whenever I join a video meeting...")
        priority = st.selectbox("Urgency", ["Low", "Medium", "High", "Critical"])
        submitted = st.form_submit_button("Analyze ticket", type="primary")
    if submitted:
        if not description.strip():
            st.warning("Please enter an issue description.")
        else:
            combined = (title + ". " + description).strip()
            predicted = predict_category(category_model, combined)
            st.success("Ticket analyzed.")
            c1, c2 = st.columns(2)
            c1.metric("Suggested category", predicted)
            c2.metric("Priority selected", priority)
            st.markdown("**Suggested next step**")
            suggestions = {
                "Network/VPN": "Check VPN status, network stability, and whether the issue occurs on another network.",
                "Email/Calendar": "Check webmail access, mailbox quota, and calendar sync status.",
                "Access/Password": "Verify account status and use the approved password-reset process.",
                "Hardware": "Check power, cables, peripherals, and device restart status.",
                "Software/Installation": "Record the application version and capture the installation error message.",
                "Other": "Collect the exact error message, steps to reproduce, and affected application."
            }
            st.write(suggestions.get(predicted, suggestions["Other"]))
            st.markdown("**Closest historical tickets**")
            matches = similar_tickets(emb, tickets, combined, top_n=3)
            st.dataframe(matches[["ticket_id", "category", "ticket_text", "similarity"]], use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Find related incidents")
    query = st.text_area("Enter a ticket or search phrase", "Outlook is not syncing my calendar")
    if st.button("Find similar tickets"):
        matches = similar_tickets(emb, tickets, query, top_n=5)
        st.dataframe(matches[["ticket_id", "category", "ticket_text", "similarity"]], use_container_width=True, hide_index=True)
        if len(matches):
            st.caption("Similarity is cosine similarity between averaged word vectors. It is a teaching baseline, not a production-grade semantic search engine.")

with tab3:
    st.subheader("Train and inspect word embeddings")
    st.write("The project builds word vectors from word-context co-occurrence using PPMI + truncated SVD.")
    words = st.text_input("Words to compare (comma separated)", "vpn, network, password, login, email, outlook")
    if st.button("Compare word similarity"):
        terms = [w.strip().lower() for w in words.split(",") if w.strip()]
        rows = []
        for w in terms:
            for candidate, score in nearest_words(emb, w, top_n=3):
                rows.append({"word": w, "similar_word": candidate, "cosine_similarity": round(float(score), 3)})
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.warning("No supplied words were found in the vocabulary.")
    st.markdown("**Word analogy**")
    a = st.text_input("A", "email")
    b = st.text_input("B", "outlook")
    c = st.text_input("C", "network")
    if st.button("Solve analogy: A is to B as C is to ?"):
        result = analogy(emb, a, b, c)
        st.write(f"Best available result: **{result or 'Not enough vocabulary/context'}**")
    st.markdown("**2D embedding visualization**")
    fig = embedding_plot(emb, ["vpn", "network", "wifi", "password", "login", "account", "email", "outlook", "calendar", "laptop", "keyboard", "printer"])
    if fig:
        st.pyplot(fig, use_container_width=True)

with tab4:
    st.subheader("Hugging Face: POS tagging and Named Entity Recognition")
    text = st.text_area("Text for linguistic analysis", "Please ask Ravi Kumar to reset the VPN password for the Hyderabad office before 3 PM.")
    if st.button("Run POS + NER"):
        with st.spinner("Loading Hugging Face models (first run may take a few minutes)..."):
            pos, ner, note = analyze_with_huggingface(text)
        st.info(note)
        left, right = st.columns(2)
        with left:
            st.markdown("**Part-of-speech tags**")
            st.dataframe(pd.DataFrame(pos), use_container_width=True, hide_index=True)
        with right:
            st.markdown("**Named entities**")
            st.dataframe(pd.DataFrame(ner), use_container_width=True, hide_index=True)
        st.caption("POS identifies grammatical roles (noun, verb, adjective, etc.). NER identifies names, organizations, locations, dates, and other entity spans.")

with tab5:
    st.subheader("Support team overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Tickets in sample", len(tickets))
    c2.metric("Categories", tickets["category"].nunique())
    c3.metric("High/Critical examples", int(tickets["priority"].isin(["High", "Critical"]).sum()))
    counts = tickets.groupby("category").size().sort_values(ascending=False)
    st.bar_chart(counts)
    st.markdown("**Sample ticket queue**")
    st.dataframe(tickets[["ticket_id", "category", "priority", "ticket_text"]], use_container_width=True, hide_index=True)
