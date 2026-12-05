from pathlib import Path
import streamlit as st
from check import clean_text, split_sentences
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Plagiarism Detection System", page_icon="🔍", layout="wide")
st.title("🔍 Plagiarism Detection System")
st.caption("Document & Sentence-Level Similarity Checker using TF-IDF and Cosine Similarity")

base_dir = Path(__file__).parent
sources_dir = base_dir / "sources"
source_files = sorted(sources_dir.glob("*.txt"))

# Sidebar: show loaded reference documents & threshold control
with st.sidebar:
    st.header("Settings & Repository")
    threshold = st.slider("Sentence Match Threshold (%)", min_value=10, max_value=100, value=40, step=5) / 100.0
    st.subheader(f"Source Files ({len(source_files)})")
    for f in source_files:
        st.write(f"📄 `{f.name}`")

# Main input area: paste text or upload a .txt file
uploaded_file = st.file_uploader("Upload a suspect .txt file (optional)", type=["txt"])
default_text = (base_dir / "suspect.txt").read_text(encoding="utf-8", errors="ignore") if (base_dir / "suspect.txt").exists() else ""

if uploaded_file is not None:
    suspect_text = uploaded_file.read().decode("utf-8", errors="ignore")
else:
    suspect_text = st.text_area("Or paste suspect text to check:", value=default_text, height=180)

if st.button("Check Plagiarism", type="primary"):
    if not suspect_text.strip():
        st.warning("Please enter or upload some text to check.")
    elif not source_files:
        st.error("No .txt files found in the sources/ folder.")
    else:
        source_names = [f.name for f in source_files]
        raw_sources = [f.read_text(encoding="utf-8", errors="ignore") for f in source_files]
        cleaned_sources = [clean_text(src) for src in raw_sources]
        suspect_clean = clean_text(suspect_text)

        # 1. Document-level similarity
        vectorizer = TfidfVectorizer(stop_words="english")
        vectors = vectorizer.fit_transform(cleaned_sources + [suspect_clean])
        scores = cosine_similarity(vectors[-1], vectors[:-1])[0]

        doc_results = sorted(
            [(source_names[i], round(float(scores[i]) * 100, 2)) for i in range(len(source_names))],
            key=lambda x: x[1],
            reverse=True,
        )

        top_file, top_score = doc_results[0]
        st.metric(label="Highest Overall Match", value=f"{top_score}%", delta=f"Source: {top_file}", delta_color="inverse")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Document Similarity Breakdown")
            for name, sc in doc_results:
                st.write(f"**{name}** — `{sc}%`")
                st.progress(min(int(sc), 100))

        # 2. Sentence-level match detection
        with col2:
            st.subheader("Flagged Matching Sentences")
            suspect_sents = split_sentences(suspect_text)
            source_sents = [(name, s) for name, raw in zip(source_names, raw_sources) for s in split_sentences(raw)]

            flagged = []
            if suspect_sents and source_sents:
                sent_vec = TfidfVectorizer(stop_words="english")
                all_clean = [clean_text(s) for _, s in source_sents] + [clean_text(s) for s in suspect_sents]
                sent_mat = sent_vec.fit_transform(all_clean)
                sim_mat = cosine_similarity(sent_mat[len(source_sents):], sent_mat[:len(source_sents)])

                for idx, sus_sent in enumerate(suspect_sents):
                    best_j = sim_mat[idx].argmax()
                    best_sc = float(sim_mat[idx][best_j])
                    if best_sc >= threshold:
                        src_name, src_sent = source_sents[best_j]
                        flagged.append((sus_sent, src_name, src_sent, round(best_sc * 100, 2)))

            if flagged:
                for sus, src_file, src_txt, sc in flagged:
                    st.error(f"**{sc}% match** with `{src_file}`\n\n- **Suspect:** {sus}\n- **Source:** {src_txt}")
            else:
                st.success("No individual sentences crossed the plagiarism threshold.")