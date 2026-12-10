"""Flag signs of AI writing in the report, following Wikipedia:Signs_of_AI_writing (WikiProject AI Cleanup).

Usage:  python docs/final_report/ai_tells_check.py docs/final_report/report.tex
Reads the LaTeX source, strips commands, citations, math and the bibliography, then reports every hit with its line.
Exit code 0 when nothing is flagged. Literal technical uses can be allowed in ALLOW below, each with a reason.
"""
import re
import sys
from collections import Counter

# Section "High density of AI vocabulary words" (all eras) plus Grok-style words.
VOCAB = [
    "additionally", "boasts", "bolstered", "crucial", "delve", "delves", "deep dive", "emphasizing", "emphasising",
    "enduring", "garner", "intricate", "intricacies", "interplay", "key", "landscape", "meticulous", "meticulously",
    "pivotal", "underscore", "underscores", "underscored", "tapestry", "testament", "valuable", "vibrant",
    "align with", "aligns with", "enhance", "enhances", "enhanced", "fostering", "highlighting", "highlight",
    "highlights", "showcasing", "showcase", "challenge", "challenges", "clearer", "dependable", "echoed", "foster",
    "leverage", "matters", "multifaceted", "practical", "prioritize", "quietly", "steady", "universally",
    "causal", "empirical", "correlate", "correlates", "moreover", "furthermore", "notably", "seamless",
    "robust", "comprehensive", "nuanced", "realm", "holistic",
]
# Phrase patterns from the guide's sections, as regexes.
PATTERNS = {
    "copula avoidance": r"\b(serves as|stands as|functions as|operates as|acts as|marks a|represents a|boasts|features a|offers a|refers to)\b",
    "negative parallelism": r"\b(not only|not just|it'?s not|it is not \w+, it|no \w+, no \w+, just)\b",
    "rather than (Y rather than X)": r"\brather than\b",
    "superficial -ing tail": r",\s*(highlighting|underscoring|emphasizing|reflecting|symbolizing|ensuring|showcasing|contributing to|fostering|cultivating|encompassing|enhancing)\b",
    "significance puffery": r"\b(plays? an? (vital|crucial|pivotal|significant|key) role|broader (impact|trends?|implications)|setting the stage|evolving landscape|focal point|indelible|deeply rooted|shaping the|key turning point|distinction is important|valuable insights?)\b",
    "vague association": r"\b(in connection with|connected (with|to)|in association with|associated with|widely associated)\b",
    "vague attribution": r"\b(experts (say|argue)|observers|some critics|many believe|widely regarded|industry reports|several (sources|publications))\b",
    "challenges-and-prospects ending": r"\b(despite (these|its|their)|future outlook|challenges and)\b",
    "canned summary": r"(^|\.\s+)(in summary|overall|in conclusion|to summarize|ultimately)\b",
    "chatbot voice": r"\b(i hope this helps|certainly!|let me know|great question|here is a revised)\b",
    "promotional": r"\b(passionate|cutting-edge|thrilled|genuinely excited|journey|incredible|groundbreaking|game-changer)\b",
    "hedging disclaimer": r"\b(this should be treated as|this does not establish|not to be confused with)\b",
    "it's important to note": r"\b(it'?s|it is) (important|worth) (to note|noting)\b",
}
DASH = {"em dash": "\u2014", "en dash": "\u2013", "latex em dash ---": "---", "latex en dash --": "--"}
ALLOW = {}  # word -> reason, for literal technical uses


def plain(tex):
    body = tex.split("\\begin{document}", 1)[1].split("\\bibliography", 1)[0]
    lines = []
    for ln in body.splitlines():
        t = re.sub(r"(?<!\\)%.*", "", ln)
        t = re.sub(r"\$[^$]*\$", " MATH ", t)
        t = re.sub(r"\\(cite[pt]?|citep|citet|ref|label|includegraphics|texttt|url)\*?(\[[^\]]*\])?\{[^}]*\}", " ", t)
        t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
        t = t.replace("{", " ").replace("}", " ").replace("~", " ")
        lines.append(t)
    return lines


def main(path):
    tex = open(path, encoding="utf-8").read()
    src_lines = tex.split("\\begin{document}", 1)[1].split("\\bibliography", 1)[0].splitlines()
    offset = tex.split("\\begin{document}", 1)[0].count("\n") + 1
    hits = []
    for i, (raw, t) in enumerate(zip(src_lines, plain(tex))):
        low = t.lower()
        for w in VOCAB:
            if w in ALLOW:
                continue
            if re.search(r"\b" + re.escape(w) + r"\b", low):
                hits.append((i + offset, "AI vocabulary", w, t.strip()[:110]))
        for name, pat in PATTERNS.items():
            for m in re.finditer(pat, low):
                hits.append((i + offset, name, m.group(0), t.strip()[:110]))
        code = re.sub(r"\\begin\{tabular.*|\$[^$]*\$", "", raw)
        for name, d in DASH.items():
            if d in code and not re.search(r"\d--\d", code):
                hits.append((i + offset, "dash", name, raw.strip()[:110]))
        if re.search(r"[\u201c\u201d\u2018\u2019]", raw):
            hits.append((i + offset, "curly quote", "", raw.strip()[:110]))
        if raw.count("\\textbf") > 1:
            hits.append((i + offset, "bold overuse", "", raw.strip()[:110]))
    # Rule of three: "A, B, and C" lists, reported for manual review.
    text = " ".join(plain(tex))
    triplets = re.findall(r"\b[\w-]+(?: [\w-]+){0,3}, [\w-]+(?: [\w-]+){0,3},? and [\w-]+(?: [\w-]+){0,3}", text)
    # Sentence rhythm: share of sentences with 8 to 20 words (the newest-model tell is a strict band).
    sents = [s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)) if len(s.split()) > 2]
    lens = [len(s.split()) for s in sents]
    band = sum(8 <= n <= 20 for n in lens) / max(len(lens), 1)
    for h in hits:
        print(f"line {h[0]:4d} | {h[1]:32s} | {h[2]:22s} | {h[3]}")
    print(f"\n{len(hits)} flagged items; counts: {dict(Counter(h[1] for h in hits))}")
    print(f"rule-of-three lists for manual review: {len(triplets)}")
    for t in triplets:
        print("   ", t)
    print(f"sentences: {len(lens)}, share with 8 to 20 words: {band:.2f}, shortest {min(lens)}, longest {max(lens)}")
    return 0 if not hits else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
