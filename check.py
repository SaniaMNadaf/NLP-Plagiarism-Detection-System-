import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.split()) >= 3]


def run_check(suspect_path: Path, sources_dir: Path, threshold: float = 0.4):
    if not suspect_path.exists():
        raise FileNotFoundError(f"Missing suspect file: {suspect_path}")

    source_files = sorted(sources_dir.glob("*.txt"))
    if not source_files:
        raise FileNotFoundError(f"No .txt files found in: {sources_dir}")

    raw_suspect = suspect_path.read_text(encoding="utf-8", errors="ignore")
    suspect_clean = clean_text(raw_suspect)

    source_names = [f.name for f in source_files]
    raw_sources = [f.read_text(encoding="utf-8", errors="ignore") for f in source_files]
    cleaned_sources = [clean_text(src) for src in raw_sources]

    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(cleaned_sources + [suspect_clean])
    scores = cosine_similarity(vectors[-1], vectors[:-1])[0]

    doc_results = sorted(
        [(source_names[i], round(float(scores[i]) * 100, 2)) for i in range(len(source_names))],
        key=lambda x: x[1],
        reverse=True,
    )

    suspect_sents = split_sentences(raw_suspect)
    source_sents = []
    for name, raw in zip(source_names, raw_sources):
        for s in split_sentences(raw):
            source_sents.append((name, s))

    flagged = []
    if suspect_sents and source_sents:
        sent_vec = TfidfVectorizer(stop_words="english")
        all_clean_sents = [clean_text(s) for _, s in source_sents] + [clean_text(s) for s in suspect_sents]
        sent_matrix = sent_vec.fit_transform(all_clean_sents)
        src_mat = sent_matrix[: len(source_sents)]
        sus_mat = sent_matrix[len(source_sents) :]

        sim_matrix = cosine_similarity(sus_mat, src_mat)
        for idx, sus_sent in enumerate(suspect_sents):
            best_j = sim_matrix[idx].argmax()
            best_score = float(sim_matrix[idx][best_j])
            if best_score >= threshold:
                src_name, src_sent = source_sents[best_j]
                flagged.append((sus_sent, src_name, src_sent, round(best_score * 100, 2)))

    return doc_results, flagged


if __name__ == "__main__":
    base_dir = Path(__file__).parent
    matches, flagged_sentences = run_check(base_dir / "suspect.txt", base_dir / "sources")

    print("=== Document Similarity Results ===")
    for filename, score in matches:
        print(f"  {filename}: {score}%")

    top_file, top_score = matches[0]
    print(f"\nHighest match: {top_score}% similar to {top_file}")

    print("\n=== Flagged Matching Sentences ===")
    if flagged_sentences:
        for sus, src_file, src_txt, sc in flagged_sentences:
            print(f"  [{sc}% match with {src_file}]")
            print(f"    Suspect: {sus}")
            print(f"    Source : {src_txt}")
    else:
        print("  No individual sentences crossed the plagiarism threshold.")