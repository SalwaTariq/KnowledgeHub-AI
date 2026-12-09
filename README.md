KnowledgeHub AI – Your Personal AI Research Assistant
KnowledgeHub AI is a Streamlit application that turns your documents and available YouTube transcripts into a searchable learning workspace. It uses Google's official google-genai Python SDK and Gemini models.
Features
Upload multiple PDF, DOCX, TXT, Markdown, and CSV files.
Add YouTube videos when a transcript is available.
Extract and split source text into manageable chunks.
Retrieve relevant passages using Gemini embeddings, with keyword-search fallback.
Ask source-grounded questions with source filenames and PDF page references.
Generate summaries, study guides, quizzes, flashcards, and FAQs.
Convert generated summaries to speech using gTTS when network access is available.
Export generated content as TXT, Markdown, and PDF.
Keep sources and chat in Streamlit session state for the active session.
Technology
Python
Streamlit
Google Gen AI Python SDK (google-genai)
Gemini text model: gemini-2.5-flash
Embedding model: gemini-embedding-001
PyPDF, python-docx, Pandas, NumPy, ReportLab
YouTube Transcript API and gTTS
Project structure
knowledgehub-ai/
├── app.py
├── requirements.txt
└── README.md
1. Get a Gemini API key
Open Google AI Studio API keys.
Sign in with your Google account.
Create an API key.
Copy it and keep it private.
Do not paste your real key into app.py, README.md, GitHub issues, screenshots, or public messages.
2. Create a GitHub repository
Sign in at GitHub.
Select New repository.
Name it knowledgehub-ai.
Choose Public or Private.
Select Create repository.
3. Add the three project files
Open your new repository.
Select Add file → Create new file.
Create app.py and paste the complete application code.
Select Commit changes.
Repeat for requirements.txt.
Repeat for README.md.
The repository root should contain all three files. Do not put app.py inside another folder unless you later change the deployment entry point.
4. Deploy on Streamlit Community Cloud
Open Streamlit Community Cloud.
Sign in using the GitHub account that owns the repository.
Select Create app.
Choose the knowledgehub-ai repository.
Set the branch to main.
Set the main file path to app.py.
Open Advanced settings before deploying.
Choose a Python version supported by Streamlit Community Cloud (Python 3.11 or 3.12 is a good choice).
Add the API secret described below.
Select Deploy and wait for the app to build.
Official deployment guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app
5. Configure Streamlit Secrets
During deployment, paste the following into the Secrets field in Advanced settings. If the app is already deployed, open its menu or Manage app → Settings → Secrets.
Use this exact format, replacing the example value with your real key:
GEMINI_API_KEY = "your_google_gemini_api_key_here"
Never commit your real API key to GitHub. Streamlit Cloud stores this value separately from your repository. The application reads it with st.secrets["GEMINI_API_KEY"], with an environment-variable fallback for local development.
Official secrets guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management
6. Run locally (optional)
Install Python 3.11 or 3.12.
Download or clone this repository.
Open a terminal in the project folder.
Install dependencies:
pip install -r requirements.txt
Create a folder named .streamlit.
Inside it, create secrets.toml with:
GEMINI_API_KEY = "your_real_api_key"
Start the application:
streamlit run app.py
Keep .streamlit/secrets.toml out of GitHub. If you use Git locally, add it to .gitignore.
How to use the app
Open Home Dashboard or My Sources.
Upload one or more supported documents, or add a YouTube URL with an available transcript.
Wait for source processing to finish.
Open AI Chat and ask questions about the material.
Use Summaries, Study Guides, Quiz Generator, Flashcards, and FAQ Generator to create learning material.
Use Audio Overview for a spoken summary when the text-to-speech service is reachable.
Download generated material in TXT, Markdown, or PDF format.
Important behavior and limitations
Session storage: Uploaded source text, embeddings, and chat history are held in Streamlit session state. They are not a permanent database. They can disappear when the session resets, the app restarts, or a new session is created.
PDF extraction: PyPDF extracts selectable text. Scanned/image-only PDFs need OCR, which is not included.
Retrieval: The app uses Gemini embeddings for semantic similarity when embedding requests work. If embedding calls fail, it falls back to simple keyword scoring. Keyword fallback is less accurate.
Source grounding: Chat instructions tell Gemini to answer only from retrieved excerpts and to state when the sources do not contain enough information. AI output can still make mistakes; check citations and verify important claims in the original documents.
Page references: PDF page numbers are preserved. DOCX, TXT, Markdown, and CSV sources are cited by filename.
YouTube: Only publicly accessible transcripts supported by the YouTube Transcript API can be fetched. Some videos have captions disabled, restricted, or unavailable. The app does not download video or audio.
Audio: gTTS uses an online text-to-speech service, so audio creation requires network access. It is not Gemini-native audio generation.
File limits: Each uploaded file is limited to 20 MB in this app. Streamlit hosting limits may also apply.
Privacy: Uploaded documents are sent in extracted text chunks to Google's Gemini API for embeddings and/or generation. Do not upload confidential material unless you are permitted to share it with that service.
API quotas: Google AI Studio API limits and model availability depend on your account, region, and current Google policies.
Troubleshooting
App says the Gemini API key is missing
Open Streamlit Cloud → your app → Manage app → Settings → Secrets.
Confirm the key is named exactly GEMINI_API_KEY.
Confirm the value is in quotation marks.
Save and reboot the app.
Invalid API key or permission error
Create or verify the key at https://aistudio.google.com/apikey.
Make sure the key has access to the Gemini Developer API.
Replace the secret in Streamlit settings. Never add the key to Python source code.
Quota exceeded / rate limit
Check the usage and limits for your Google AI Studio project.
Wait for the quota window to reset or use an eligible model/project.
Avoid repeatedly clicking generation buttons.
No text extracted from a PDF
Check whether you can select and copy text from the PDF.
Scanned PDFs need OCR before upload; OCR is not included in this version.
YouTube transcript unavailable
Try a video that has captions/transcripts enabled.
Check that the URL is a standard YouTube watch, youtu.be, embed, or Shorts URL.
App fails during dependency installation
Open Streamlit Cloud app logs and read the first package error.
Confirm requirements.txt is in the repository root.
Use Python 3.11 or 3.12 in Advanced settings.
Reboot after changing dependencies.
Chat returns that it cannot find the answer
Confirm the relevant document is listed under My Sources.
Try a more specific question using words from the document.
Make sure the PDF contains selectable text.
If embedding requests are unavailable, keyword retrieval may miss related wording.
Security reminder
Never commit your actual Gemini API key to GitHub. Use Streamlit Cloud Secrets for deployment and a local .streamlit/secrets.toml file for local development. Keep the local secrets file out of version control.
