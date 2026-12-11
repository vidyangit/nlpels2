# ELS2 Project: Helpdesk Ticket Intelligence

A complete, teachable NLP application for software employees and IT support teams.

## Case study
Employees raise everyday tickets about VPN, Wi-Fi, Outlook, passwords, permissions, laptops, printers, and software installation. The app:
1. Accepts a new ticket through a Streamlit front end.
2. Suggests a ticket category using TF-IDF + Logistic Regression.
3. Retrieves similar historical incidents using trained word embeddings and cosine similarity.
4. Trains distributional word embeddings from the supplied corpus using word-context co-occurrence, PPMI, and truncated SVD.
5. Visualizes selected embeddings in 2D using PCA.
6. Demonstrates word similarity and the vector analogy operation.
7. Uses pretrained Hugging Face token-classification models for POS tagging and NER.

This is an educational prototype. It is not a production ticketing system and must not be used to expose confidential employee data.

## Run locally

Recommended: Python 3.10 or 3.11.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown by Streamlit (usually http://localhost:8501).

The Hugging Face models download on the first use of the POS & NER tab. That first run needs internet access and may take a few minutes. The ticket categorization, similarity search, embeddings, and dashboard work without downloading Hugging Face models.

## Project structure

```text
els2_helpdesk_nlp_project/
├── app.py
├── src/
│   └── nlp_engine.py
├── data/
│   └── helpdesk_tickets.csv
├── exercises/
│   └── student_exercises.md
├── instructor/
│   └── 2_hour_teaching_plan.md
├── requirements.txt
└── README.md
```

## Important teaching notes
- The custom embedding model is trained on a small teaching corpus. Similarity and analogy results may be imperfect; discuss data sparsity and corpus bias.
- The app averages known word vectors to represent a ticket. This is a simple baseline, not a contextual sentence embedding.
- The category classifier is trained and evaluated on a tiny sample only for demonstration. Do not report its training accuracy as real-world performance.
- POS and NER are different tasks. POS labels grammatical roles; NER labels real-world entity spans.
- NER may identify names and locations. Do not paste real employee, customer, or confidential data into public models.

## Learning outcomes mapped to ELS2
| ELS2 item | Where demonstrated |
|---|---|
| Train word embeddings | `train_embeddings()` in `src/nlp_engine.py` |
| Visualize embeddings | Word embeddings tab (PCA plot) |
| Semantic similarity | `nearest_words()` and similar-ticket retrieval |
| Analogy tasks | `analogy()` vector arithmetic |
| Hugging Face | `analyze_with_huggingface()` pipelines |
| POS tagging | POS output in POS & NER tab |
| NER | Entity extraction in POS & NER tab |
