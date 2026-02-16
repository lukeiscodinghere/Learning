import re
import random
import argparse
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import fitz  # PyMuPDF
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


# -----------------------------
# Data structures
# -----------------------------
@dataclass
class MCQ:
    question: str
    choices: List[str]
    answer: str
    explanation: str = ""


@dataclass
class Cloze:
    prompt: str
    answer: str
    context: str = ""


# -----------------------------
# PDF -> text
# -----------------------------
def extract_text_from_pdf(path: str, max_pages: Optional[int] = None) -> str:
    doc = fitz.open(path)
    texts = []
    for i, page in enumerate(doc):
        if max_pages is not None and i >= max_pages:
            break
        texts.append(page.get_text("text"))
    doc.close()
    return "\n".join(texts)


# -----------------------------
# Basic text cleanup + sentence splitting
# -----------------------------
def normalize_text(text: str) -> str:
    
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
   
    text = re.sub(r"\r\n?", "\n", text)
    
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    candidates = re.split(r"(?<=[.!?])\s+(?=[A-ZÄÖÜ])", text)
    sentences = []
    for s in candidates:
        s = s.strip()
        if len(s) < 40:
            continue
        # avoid lines
        if re.fullmatch(r"\d+(\s+\d+)*", s):
            continue
        sentences.append(s)
    return sentences


# -----------------------------
# Keyword extraction
# -----------------------------
GERMAN_STOPWORDS = {
    "und","oder","aber","dass","das","die","der","den","dem","des","ein","eine","einer","eines","einem",
    "ist","sind","war","waren","sein","werden","wird","im","in","am","an","auf","aus","bei","mit","von",
    "für","zu","zum","zur","als","auch","nicht","nur","man","kann","können","könnte","muss","müssen",
    "sowie","wie","wir","ihr","sie","er","es","ich","du","nach","vor","über","unter","zwischen","durch",
    "ohne","gegen","wenn","weil","dann","diese","dieser","dieses","einen","einem","einer"
}

def build_keyword_pool(sentences: List[str], top_k_per_sentence: int = 3) -> Tuple[List[str], Dict[int, List[str]]]:
    """
    Returns:
      - global keyword pool (unique)
      - per-sentence keyword list
    """
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=list(GERMAN_STOPWORDS),
        ngram_range=(1, 2),
        max_features=3000
    )
    tfidf = vectorizer.fit_transform(sentences)
    vocab = vectorizer.get_feature_names_out()

    per_sentence: Dict[int, List[str]] = {}
    global_set = set()

    for idx in range(tfidf.shape[0]):
        row = tfidf[idx].toarray().ravel()
        if row.sum() == 0:
            per_sentence[idx] = []
            continue
        top_idx = row.argsort()[-top_k_per_sentence:][::-1]
        kws = []
        for j in top_idx:
            kw = vocab[j].strip()
            
            if len(kw) < 4:
                continue
            kws.append(kw)
            global_set.add(kw)
        per_sentence[idx] = kws

    return sorted(global_set), per_sentence


# -----------------------------
# Quiz generation
# -----------------------------
def make_cloze_from_sentence(sentence: str, keywords: List[str]) -> Optional[Cloze]:
    
    for kw in keywords:
        
        if re.search(rf"\b{re.escape(kw)}\b", sentence, flags=re.IGNORECASE):
            answer = kw
            prompt = re.sub(rf"\b{re.escape(kw)}\b", "_____", sentence, flags=re.IGNORECASE, count=1)
            return Cloze(prompt=prompt, answer=answer, context=sentence)
    return None


def make_mcq_from_sentence(sentence: str, keywords: List[str], global_pool: List[str], n_choices: int = 4) -> Optional[MCQ]:
    
    target = None
    for kw in keywords:
        if re.search(rf"\b{re.escape(kw)}\b", sentence, flags=re.IGNORECASE):
            target = kw
            break
    if not target:
        return None

    question = re.sub(rf"\b{re.escape(target)}\b", "_____", sentence, flags=re.IGNORECASE, count=1)

    distractors = [w for w in global_pool if w.lower() != target.lower()]
    random.shuffle(distractors)
    distractors = distractors[: max(0, n_choices - 1)]

    
    if len(distractors) < n_choices - 1:
        return None

    choices = distractors + [target]
    random.shuffle(choices)

    return MCQ(
        question=question,
        choices=choices,
        answer=target,
        explanation=""
    )


def generate_quiz(
    pdf_path: str,
    max_pages: Optional[int],
    n_cloze: int,
    n_mcq: int,
    seed: int = 42
) -> Tuple[List[Cloze], List[MCQ]]:
    random.seed(seed)

    raw = extract_text_from_pdf(pdf_path, max_pages=max_pages)
    text = normalize_text(raw)
    sentences = split_sentences(text)

    if not sentences:
        raise RuntimeError("Keine geeigneten Sätze gefunden (PDF evtl. nur als Bild oder stark formatiert).")

    global_pool, per_sentence_kws = build_keyword_pool(sentences, top_k_per_sentence=3)

    
    def_score = []
    for i, s in enumerate(sentences):
        kws = per_sentence_kws.get(i, [])
        score = len(kws)
        if re.search(r"\b(ist|sind|bezeichnet|definiert|nennt man|bedeutet)\b", s, flags=re.IGNORECASE):
            score += 2
        if ":" in s:
            score += 1
        def_score.append((score, i))

    def_score.sort(reverse=True)

    clozes: List[Cloze] = []
    mcqs: List[MCQ] = []

    # Cloze first
    for _, idx in def_score:
        if len(clozes) >= n_cloze:
            break
        c = make_cloze_from_sentence(sentences[idx], per_sentence_kws.get(idx, []))
        if c:
            clozes.append(c)

    # generate MCQ
    for _, idx in def_score:
        if len(mcqs) >= n_mcq:
            break
        m = make_mcq_from_sentence(sentences[idx], per_sentence_kws.get(idx, []), global_pool, n_choices=4)
        if m:
            mcqs.append(m)

    return clozes, mcqs


# -----------------------------
# Export (CSV)
# -----------------------------
def export_anki_csv(clozes: List[Cloze], mcqs: List[MCQ], out_path: str) -> None:
    """
    Produces a CSV with two columns: Front, Back.
    - Cloze: Front = prompt, Back = answer (+ context)
    - MCQ:   Front = question + choices, Back = answer
    """
    rows = []

    for c in clozes:
        back = f"**Antwort:** {c.answer}<br><br><small>{c.context}</small>"
        rows.append({"Front": c.prompt, "Back": back})

    for m in mcqs:
        choices_html = "<br>".join([f"{chr(65+i)}) {ch}" for i, ch in enumerate(m.choices)])
        front = f"{m.question}<br><br>{choices_html}"
        back = f"**Richtig:** {m.answer}"
        rows.append({"Front": front, "Back": back})

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Exportiert: {out_path} ({len(rows)} Karten)")


def main():
    ap = argparse.ArgumentParser(description="PDF -> Quiz (Cloze + MCQ) -> Anki CSV")
    ap.add_argument("pdf", help="Pfad zur PDF-Datei")
    ap.add_argument("--out", default="anki_quiz.csv", help="Output CSV")
    ap.add_argument("--max-pages", type=int, default=None, help="Max. Seiten (z.B. 20)")
    ap.add_argument("--cloze", type=int, default=25, help="Anzahl Cloze-Karten")
    ap.add_argument("--mcq", type=int, default=15, help="Anzahl MCQ-Karten")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    args = ap.parse_args()

    clozes, mcqs = generate_quiz(
        pdf_path=args.pdf,
        max_pages=args.max_pages,
        n_cloze=args.cloze,
        n_mcq=args.mcq,
        seed=args.seed
    )
    export_anki_csv(clozes, mcqs, args.out)


if __name__ == "__main__":
    main()
