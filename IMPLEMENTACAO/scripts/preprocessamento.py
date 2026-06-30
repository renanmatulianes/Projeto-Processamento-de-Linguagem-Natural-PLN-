# ################################################################
# PROJETO FINAL
#
# Universidade Federal de Sao Carlos (UFSCAR)
# Departamento de Computacao - Sorocaba (DComp-So)
# Disciplina: Processamento de Linguagem Natural
# Prof. Tiago A. Almeida
#
#
# Nome: João Augusto Luvizotto, Pedro Andrade Dorighello, Renan Matulianes Arnaldo
# RA: 823078, 824321, 824743
# ################################################################

# Arquivo com todas as funcoes e codigos referentes ao preprocessamento

"""Rotinas de limpeza e normalizacao dos documentos juridicos."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Iterable

import pandas as pd

try:
    from nltk.stem.snowball import PortugueseStemmer
except ImportError:  # pragma: no cover - o pipeline funciona sem NLTK.
    PortugueseStemmer = None

try:
    from nltk.corpus import stopwords as nltk_stopwords
except ImportError:  # pragma: no cover - o pipeline funciona sem NLTK.
    nltk_stopwords = None


VALID_CATEGORIES = (0, 1, 2, 3, 4)

CLASS_NAMES = {
    0: "Acordao",
    1: "Agravo de Recurso Extraordinario",
    2: "Despacho",
    3: "Recurso Extraordinario",
    4: "Sentenca",
}

# Lista pequena e controlada para manter o pipeline independente de downloads.
PORTUGUESE_STOPWORDS = frozenset(
    {
        "a",
        "ao",
        "aos",
        "aquela",
        "aquele",
        "aqueles",
        "as",
        "ate",
        "com",
        "como",
        "da",
        "das",
        "de",
        "dela",
        "dele",
        "depois",
        "desde",
        "do",
        "dos",
        "e",
        "ela",
        "elas",
        "ele",
        "eles",
        "em",
        "entre",
        "era",
        "eram",
        "essa",
        "essas",
        "esse",
        "esses",
        "esta",
        "estao",
        "estas",
        "estava",
        "estavam",
        "este",
        "estes",
        "eu",
        "foi",
        "foram",
        "ha",
        "isso",
        "isto",
        "ja",
        "lhe",
        "lhes",
        "mais",
        "mas",
        "me",
        "mesma",
        "mesmas",
        "mesmo",
        "mesmos",
        "meu",
        "minha",
        "muito",
        "na",
        "nas",
        "nao",
        "nem",
        "no",
        "nos",
        "nossa",
        "nosso",
        "num",
        "o",
        "os",
        "ou",
        "para",
        "pela",
        "pelas",
        "pelo",
        "pelos",
        "por",
        "porque",
        "que",
        "se",
        "sem",
        "ser",
        "seu",
        "seus",
        "sua",
        "suas",
        "tambem",
        "te",
        "tem",
        "tendo",
        "ter",
        "toda",
        "todas",
        "todo",
        "todos",
        "um",
        "uma",
        "umas",
        "uns",
        "voce",
    }
)

_TOKEN_RE = re.compile(r"(?u)\b[a-zA-ZÀ-ÿ][a-zA-ZÀ-ÿ0-9ºª_-]{1,}\b")
_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"\b(?:https?://|www\.)\S+\b", flags=re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", flags=re.IGNORECASE)
_LEGAL_PLACEHOLDER_RE = re.compile(
    r"\b(ARTIGO|LEI|DECRETO|SUMULA|S[UÚ]MULA|EMAIL|SITE)_?[0-9A-Zºª-]*\b",
    flags=re.IGNORECASE,
)
_PLACEHOLDER_ALIASES = {
    "artigo": "artigo",
    "lei": "lei",
    "decreto": "decreto",
    "sumula": "sumula",
    "súmula": "sumula",
    "email": "email",
    "site": "site",
}
_MOJIBAKE_MARKERS = ("Ãƒ", "Ã‚", "Ã", "Â", "â€", "�")


def strip_accents(text: str) -> str:
    """Remove acentos sem depender de bibliotecas externas."""

    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _mojibake_score(text: str) -> int:
    return sum(text.count(marker) for marker in _MOJIBAKE_MARKERS) + text.count("�") * 2


def repair_mojibake(text: object) -> str:
    """Corrige casos em que UTF-8 foi lido como latin-1 uma ou mais vezes."""

    if text is None:
        return ""

    best = str(text)
    best_score = _mojibake_score(best)

    for _ in range(3):
        if best_score == 0:
            break

        candidates = []
        for encoding in ("latin-1", "cp1252"):
            try:
                candidates.append(best.encode(encoding).decode("utf-8"))
            except UnicodeError:
                continue
        if not candidates:
            break

        candidate = min(candidates, key=_mojibake_score)
        candidate_score = _mojibake_score(candidate)
        if candidate_score >= best_score:
            break
        best = candidate
        best_score = candidate_score

    return best


def unwrap_body(text: object) -> str:
    """Remove o envelope textual '{"..."}' presente nos CSVs."""

    value = repair_mojibake(text).strip()
    if value.startswith("{") and value.endswith("}"):
        value = value[1:-1].strip()
    if value.startswith('"') and value.endswith('"'):
        value = value[1:-1]
    return value.replace('""', '"').strip()


def _replace_placeholder(match: re.Match[str]) -> str:
    placeholder = match.group(1).casefold()
    return _PLACEHOLDER_ALIASES.get(placeholder, strip_accents(placeholder))


def clean_text(text: object, *, lowercase: bool = True, remove_accents: bool = False) -> str:
    """Limpa ruídos evidentes sem destruir a estrutura lexical do documento."""

    value = unwrap_body(text)
    value = _URL_RE.sub(" site ", value)
    value = _EMAIL_RE.sub(" email ", value)
    value = _LEGAL_PLACEHOLDER_RE.sub(_replace_placeholder, value)
    value = value.replace("_", " ")
    value = value.replace("\x00", " ")
    value = _WHITESPACE_RE.sub(" ", value).strip()

    if lowercase:
        value = value.lower()
    if remove_accents:
        value = strip_accents(value)

    return value


def tokenize_text(
    text: object,
    *,
    remove_stopwords: bool = False,
    remove_accents: bool = False,
    min_length: int = 2,
) -> list[str]:
    """Tokeniza palavras juridicas e, se solicitado, remove stop words."""

    value = clean_text(text, remove_accents=remove_accents)
    stopwords = get_stopwords(remove_accents=remove_accents)

    tokens = [token.lower() for token in _TOKEN_RE.findall(value)]
    tokens = [token for token in tokens if len(token) >= min_length]
    if remove_stopwords:
        tokens = [token for token in tokens if token not in stopwords]
    return tokens


@lru_cache(maxsize=2)
def get_stopwords(*, remove_accents: bool = True) -> frozenset[str]:
    """Carrega stop words em portugues sem depender obrigatoriamente de downloads."""

    words = set(PORTUGUESE_STOPWORDS)
    if nltk_stopwords is not None:
        try:
            words.update(nltk_stopwords.words("portuguese"))
        except LookupError:
            pass

    repaired_words = {repair_mojibake(word).lower() for word in words}
    if remove_accents:
        repaired_words = {strip_accents(word) for word in repaired_words}
    return frozenset(repaired_words)


@lru_cache(maxsize=1)
def _portuguese_stemmer():
    if PortugueseStemmer is None:
        return None
    return PortugueseStemmer()


def stem_tokens(tokens: Iterable[str]) -> list[str]:
    """Aplica reducao morfologica leve para comparar com o texto limpo."""

    stemmer = _portuguese_stemmer()
    if stemmer is None:
        return list(tokens)
    return [stemmer.stem(token) for token in tokens]


def preprocess_model_text(text: object) -> str:
    """Preprocessamento preservador usado pelos modelos de palavras."""

    return clean_text(text, remove_accents=False)


def preprocess_stemmed_text(text: object) -> str:
    """Versao tokenizada, sem stop words e com stemming para experimentos."""

    tokens = tokenize_text(text, remove_stopwords=True, remove_accents=True)
    return " ".join(stem_tokens(tokens))


@lru_cache(maxsize=1)
def _spacy_model():
    try:
        import spacy
    except ImportError as exc:  # pragma: no cover - dependencia opcional.
        raise ImportError(
            "spaCy nao esta instalado. Instale spacy e o modelo pt_core_news_sm "
            "para usar lematizacao, NER e PoS."
        ) from exc

    for model_name in ("pt_core_news_sm", "pt_core_news_md", "pt_core_news_lg"):
        try:
            return spacy.load(model_name, disable=("parser",))
        except OSError:
            continue

    raise OSError(
        "Nenhum modelo spaCy de portugues encontrado. Execute, por exemplo: "
        "python -m spacy download pt_core_news_sm"
    )


def lemmatize_text(text: object, *, remove_stopwords: bool = True, remove_accents: bool = True) -> str:
    """Lematiza com spaCy quando o modelo de portugues estiver instalado."""

    nlp = _spacy_model()
    value = clean_text(text, remove_accents=False)
    stopwords = get_stopwords(remove_accents=remove_accents)
    lemmas: list[str] = []
    for token in nlp(value):
        lemma = token.lemma_.strip().lower()
        if not lemma or token.is_space or token.is_punct or token.like_num:
            continue
        if remove_accents:
            lemma = strip_accents(lemma)
        if remove_stopwords and lemma in stopwords:
            continue
        if len(lemma) >= 2:
            lemmas.append(lemma)
    return " ".join(lemmas)


def preprocessing_diagnostics(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Resume o que o pre-processamento esta fazendo nas duas particoes."""

    rows = []
    for split, frame in (("treino", train_df), ("teste", test_df)):
        raw = frame["Body"].astype(str)
        cleaned = raw.map(clean_text)
        stemmed = raw.map(preprocess_stemmed_text)
        rows.append(
            {
                "split": split,
                "linhas": len(frame),
                "mojibake_antes": int(raw.map(_mojibake_score).gt(0).sum()),
                "mojibake_depois": int(cleaned.map(_mojibake_score).gt(0).sum()),
                "media_caracteres_limpos": round(float(cleaned.str.len().mean()), 2),
                "media_tokens_limpos": round(float(cleaned.str.split().map(len).mean()), 2),
                "media_tokens_sem_stopwords_stemming": round(float(stemmed.str.split().map(len).mean()), 2),
                "vocabulario_limpo_aprox": int(pd.Series(" ".join(cleaned.head(3000)).split()).nunique()),
                "vocabulario_stemming_aprox": int(pd.Series(" ".join(stemmed.head(3000)).split()).nunique()),
            }
        )
    return pd.DataFrame(rows)


def preprocessing_examples(df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Mostra exemplos lado a lado para auditar limpeza e reducao morfologica."""

    examples = df[["Id", "Category", "Body"]].head(n).copy()
    examples["original"] = examples["Body"].astype(str).str.slice(0, 350)
    examples["limpo"] = examples["Body"].map(clean_text).str.slice(0, 350)
    examples["sem_stopwords_stemming"] = examples["Body"].map(preprocess_stemmed_text).str.slice(0, 350)
    return examples.drop(columns="Body")


def token_statistics(texts: Iterable[object], *, remove_stopwords: bool = True) -> pd.DataFrame:
    """Conta frequencias de tokens para tabelas rapidas no notebook."""

    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(tokenize_text(text, remove_stopwords=remove_stopwords, remove_accents=True))
    return pd.DataFrame(counter.most_common(), columns=["token", "frequencia"])
