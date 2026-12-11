# Student exercises — Helpdesk Ticket Intelligence

Work individually or in pairs. Use synthetic data only.

## Exercise 1 — Extend the knowledge base (8 minutes)
Add at least four rows to `data/helpdesk_tickets.csv` for realistic developer-support issues:
- Git repository access
- Jenkins/CI build failure
- Docker image build problem
- Database connection timeout

Assign a sensible category and priority. Restart or rerun the app and inspect the embedding results.

**Discuss:** Which words appear related? Which terms are missing from the vocabulary?

## Exercise 2 — Similar incident search (6 minutes)
Try these queries in the Similar tickets tab:
1. `Outlook calendar events are not updating`
2. `I cannot log in to the source code repository`
3. `Docker build fails because a package is missing`

Record the top two results and their similarity values.

**Discuss:** Does the most similar ticket always provide the correct fix? Why or why not?

## Exercise 3 — POS and NER (10 minutes)
Run the POS & NER tab with:

`On Friday, Ananya from Acme Systems reported that Jenkins cannot deploy to the Hyderabad server.`

Write down:
- The verbs and nouns identified by POS.
- The person, organization, and location entities identified by NER.
- One token or entity that was incorrectly labeled or missed.

## Exercise 4 — Modify the application (10 minutes)
Choose one:
- Add a new ticket category and at least three matching examples.
- Add a “Department” column to the CSV and display it in the dashboard.
- Add a filter for High and Critical tickets.
- Change similar-ticket retrieval from top 3 to top 5 in the ticket submission screen.

## Exercise 5 — Think like a software engineer
Answer briefly:
1. What happens if the incoming ticket uses words never seen in the training corpus?
2. Why should we not automatically close a ticket based only on semantic similarity?
3. Which metrics would you use to evaluate category prediction?
4. What privacy controls are needed before using real employee tickets?

## Optional challenge
Replace averaged word embeddings with a Hugging Face sentence-transformer model and compare retrieval quality. Keep the original implementation as a baseline.
