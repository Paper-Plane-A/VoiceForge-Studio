# -*- coding: utf-8 -*-
"""Offline ASR hotword parsing, prompt formatting, and Mandarin pinyin/homophone correction."""

import re
from functools import lru_cache
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

try:
    from pypinyin import Style, lazy_pinyin  # type: ignore

    _HAS_PYPINYIN = True
except ImportError:
    Style = None  # type: ignore
    lazy_pinyin = None  # type: ignore
    _HAS_PYPINYIN = False

_DELIM_RE = re.compile(r"[\r\n,，、;；\t]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_HAS_ALPHA_RE = re.compile(r"[A-Za-z]")

_INITIALS_SORTED = (
    "zh", "ch", "sh",
    "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w",
)

_FINAL_FUZZY_MAP: Dict[str, str] = {
    "ang": "an",
    "eng": "en",
    "ing": "in",
    "iang": "ian",
    "uang": "uan",
}

_CONFUSABLE_INITIAL_PAIRS: Set[FrozenSet[str]] = {
    frozenset(("m", "n")),
    frozenset(("n", "l")),
    frozenset(("f", "h")),
    frozenset(("z", "zh")),
    frozenset(("c", "ch")),
    frozenset(("s", "sh")),
    frozenset(("r", "l")),
    frozenset(("b", "p")),
    frozenset(("d", "t")),
    frozenset(("g", "k")),
    frozenset(("j", "q")),
    frozenset(("q", "x")),
    frozenset(("j", "x")),
}


def parse_hotwords(raw_text: str) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Parse raw hotwords string into `(keywords, explicit_replacements)` sorted longest-first."""
    if not raw_text or not raw_text.strip():
        return [], []

    keywords: List[str] = []
    seen_kw: Set[str] = set()
    replacements: List[Tuple[str, str]] = []
    seen_rep: Set[Tuple[str, str]] = set()

    def _add_kw(term: str) -> None:
        clean = term.strip()
        if clean and clean not in seen_kw:
            seen_kw.add(clean)
            keywords.append(clean)

    for chunk in _DELIM_RE.split(raw_text.strip()):
        item = chunk.strip()
        if not item:
            continue

        rep_sep: Optional[str] = None
        for sep in ("=>", "->", "="):
            if sep in item:
                rep_sep = sep
                break

        if rep_sep is not None:
            wrong, right = [part.strip() for part in item.split(rep_sep, 1)]
            if _HAS_CJK_RE.search(right) and re.search(r"\s+", right) and wrong and not re.search(r"\s+", wrong):
                parts = [p for p in right.split() if p]
                right_primary = parts[0]
                for extra_kw in parts[1:]:
                    _add_kw(extra_kw)
                right = right_primary
            if wrong and right and wrong != right:
                pair = (wrong, right)
                if pair not in seen_rep:
                    seen_rep.add(pair)
                    replacements.append(pair)
                _add_kw(right)
            elif right:
                _add_kw(right)
            continue

        if _HAS_CJK_RE.search(item) and re.search(r"\s+", item):
            for sub in item.split():
                _add_kw(sub)
        else:
            _add_kw(item)

    replacements.sort(key=lambda pair: len(pair[0]), reverse=True)
    keywords.sort(key=len, reverse=True)
    return keywords, replacements


def _split_syllable(syl: str) -> Tuple[str, str]:
    clean = re.sub(r"[^a-z]", "", (syl or "").lower())
    for ini in _INITIALS_SORTED:
        if clean.startswith(ini):
            return ini, clean[len(ini):]
    return "", clean


@lru_cache(maxsize=2048)
def _normalize_fuzzy_pinyin(syl: str) -> str:
    ini, fin = _split_syllable(syl)
    if ini in ("zh", "ch", "sh"):
        ini = ini[0]
    elif ini == "l":
        ini = "n"
    fin = _FINAL_FUZZY_MAP.get(fin, fin)
    return ini + fin


def _normalize_final(syl: str) -> str:
    _, fin = _split_syllable(syl)
    return _FINAL_FUZZY_MAP.get(fin, fin)


def _syllable_near_match(s1: str, s2: str) -> bool:
    if _normalize_fuzzy_pinyin(s1) == _normalize_fuzzy_pinyin(s2):
        return True
    ini1, _ = _split_syllable(s1)
    ini2, _ = _split_syllable(s2)
    if _normalize_final(s1) != _normalize_final(s2):
        return False
    return frozenset((ini1, ini2)) in _CONFUSABLE_INITIAL_PAIRS


def _extract_cjk_pinyin(text: str) -> List[str]:
    if not _HAS_PYPINYIN or lazy_pinyin is None or Style is None or not text:
        return []
    res = lazy_pinyin(text, style=Style.NORMAL, errors=lambda x: list(x))
    if len(res) != len(text):
        return []
    return [str(s).lower() for s in res]


def _apply_cjk_phonetic_hotwords(
    text: str,
    cjk_kws: List[Tuple[str, List[str]]],
) -> Tuple[str, int]:
    if not text or not cjk_kws or not _HAS_PYPINYIN:
        return text, 0

    hits = 0

    def _replace_run(match: re.Match) -> str:
        nonlocal hits
        run = match.group(0)
        run_len = len(run)
        if run_len < 2:
            return run
        run_py = _extract_cjk_pinyin(run)
        if len(run_py) != run_len:
            return run

        protected = set()
        for kw, _ in cjk_kws:
            start = run.find(kw)
            while start != -1:
                protected.update(range(start, start + len(kw)))
                start = run.find(kw, start + 1)
        out_parts: List[str] = []
        pos = 0
        while pos < run_len:
            if pos in protected:
                out_parts.append(run[pos])
                pos += 1
                continue
            matches = []
            for kw, kw_py in cjk_kws:
                L = len(kw)
                if pos + L > run_len:
                    continue
                cand = run[pos : pos + L]
                if any(i in protected for i in range(pos, pos + L)):
                    continue
                cand_py = run_py[pos : pos + L]
                exact_flags = [
                    _normalize_fuzzy_pinyin(cand_py[j]) == _normalize_fuzzy_pinyin(kw_py[j])
                    for j in range(L)
                ]
                exact_fuzzy = sum(1 for flag in exact_flags if flag)

                is_hit = False
                if exact_fuzzy == L:
                    is_hit = True
                elif L >= 3 and exact_fuzzy == L - 1:
                    diff_idx = exact_flags.index(False)
                    if _syllable_near_match(cand_py[diff_idx], kw_py[diff_idx]):
                        is_hit = True
                elif L == 2 and exact_fuzzy == 1:
                    same_idx = exact_flags.index(True)
                    diff_idx = 1 - same_idx
                    if cand[same_idx] == kw[same_idx] and _syllable_near_match(cand_py[diff_idx], kw_py[diff_idx]):
                        is_hit = True

                if is_hit:
                    matches.append((L, sum(a == b for a, b in zip(cand_py, kw_py)), kw))
            matches.sort(reverse=True)
            if matches and (len(matches) == 1 or matches[0][:2] != matches[1][:2]):
                matched_kw = matches[0][2]
                out_parts.append(matched_kw)
                hits += 1
                pos += len(matched_kw)
            else:
                out_parts.append(run[pos])
                pos += 1
        return "".join(out_parts)

    updated = _CJK_RUN_RE.sub(_replace_run, text)
    return updated, hits


def apply_hotwords_to_text(text: str, raw_hotwords: str) -> Tuple[str, int]:
    """Apply explicit replacements, English casing normalization, and CJK phonetic correction."""
    if not text or not raw_hotwords or not raw_hotwords.strip():
        return text, 0

    keywords, replacements = parse_hotwords(raw_hotwords)
    if not keywords and not replacements:
        return text, 0

    result = text
    total_hits = 0

    # 1. Explicit wrong => right rules
    if replacements:
        # Match against the original input once. Never feed replacement output into another rule.
        mapping = {}
        for wrong, right in replacements:
            mapping.setdefault(wrong, right)
        pattern = re.compile("|".join(re.escape(term) for term in mapping))
        result, total_hits = pattern.subn(lambda match: mapping[match.group(0)], result)

    # 2. ASCII / English word-boundary casing normalization
    for kw in keywords:
        if len(kw) >= 2 and _HAS_ALPHA_RE.search(kw) and not _HAS_CJK_RE.search(kw):
            pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(kw) + r"(?![A-Za-z0-9_])", re.I)

            def _case_sub(m: re.Match, target: str = kw) -> str:
                nonlocal total_hits
                if m.group(0) != target:
                    total_hits += 1
                return target

            result = pat.sub(_case_sub, result)

    # 3. Pure CJK phonetic / near-homophone correction
    cjk_kws: List[Tuple[str, List[str]]] = []
    for kw in keywords:
        if len(kw) >= 2 and _CJK_RUN_RE.fullmatch(kw):
            py = _extract_cjk_pinyin(kw)
            if len(py) == len(kw):
                cjk_kws.append((kw, py))

    if cjk_kws:
        result, cjk_hits = _apply_cjk_phonetic_hotwords(result, cjk_kws)
        total_hits += cjk_hits

    return result, total_hits


def apply_hotwords_to_entries(
    entries: List[Tuple[float, float, str]],
    raw_hotwords: str,
) -> Tuple[List[Tuple[float, float, str]], int]:
    if not raw_hotwords or not raw_hotwords.strip():
        return entries, 0
    out: List[Tuple[float, float, str]] = []
    total_hits = 0
    for s, e, txt in entries:
        fixed, hits = apply_hotwords_to_text(txt, raw_hotwords)
        total_hits += hits
        out.append((s, e, fixed))
    return out, total_hits


def format_whisper_hotword_args(raw_hotwords: str) -> Tuple[str, str]:
    keywords, _ = parse_hotwords(raw_hotwords)
    if not keywords:
        return "", ""
    return " ".join(keywords[:60]), "专有名词：" + "、".join(keywords[:40])
