"""Local SOP retriever that returns source text rather than free-form claims."""

from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Passage:
    source: str
    section: str
    text: str


class ManualRetriever:
    def __init__(self, directory: Path):
        self.passages = self._load(directory)
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        if self.passages:
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            self.matrix = self.vectorizer.fit_transform([item.text for item in self.passages])

    @staticmethod
    def _load(directory: Path) -> list[Passage]:
        passages: list[Passage] = []
        for path in sorted([*directory.glob("*.md"), *directory.glob("*.txt")]):
            section = "General"
            lines: list[str] = []
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("#"):
                    if lines:
                        passages.append(Passage(path.name, section, " ".join(lines)))
                        lines = []
                    section = line.lstrip("# ").strip() or "General"
                elif line.strip():
                    lines.append(line.strip())
                    if len(" ".join(lines)) > 700:
                        passages.append(Passage(path.name, section, " ".join(lines)))
                        lines = []
            if lines:
                passages.append(Passage(path.name, section, " ".join(lines)))
        return passages

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if not self.passages or self.vectorizer is None or self.matrix is None:
            return []
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()
        indices = scores.argsort()[::-1][:top_k]
        return [
            {"source": self.passages[i].source, "section": self.passages[i].section,
             "excerpt": self.passages[i].text[:500], "relevance": round(float(scores[i]), 4)}
            for i in indices if scores[i] > 0
        ]
