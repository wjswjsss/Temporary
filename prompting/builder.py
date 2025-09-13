# multivqa/prompting/builder.py

CLEVR_COLORS = ["gray","red","blue","green","brown","purple","cyan","yellow"]
CLEVR_SHAPES = ["sphere","cube","cylinder"]
CLEVR_SIZES  = ["small","large"]
CLEVR_MATS   = ["metal","rubber"]

SCHEMA_RULES = f"""
You are given a list of objects with fields:
  c:<color>          where color ∈ {", ".join(CLEVR_COLORS)}
  shape:<shape>      where shape ∈ {", ".join(CLEVR_SHAPES)}
  size:<size>        where size ∈ {", ".join(CLEVR_SIZES)}
  material:<material> where material ∈ {", ".join(CLEVR_MATS)}
Normalization rules:
  - Treat "grey" as "gray".
  - If the question uses "tiny" or "medium", interpret them as "small".
Answer policy:
  - For exist: reply exactly "Yes" or "No".
  - For count: reply with a single non-negative integer.
  - For color queries: reply with exactly one word from {", ".join(CLEVR_COLORS)}.
  - For “same shape/size/material/color” use literal equality on the fields above.
Only use the provided object list; do not hallucinate.
"""

def build_vqa_prompt(tokens_line, question, fewshots=2, qtype=None):
    base = [
        "You are a careful VQA solver for the CLEVR dataset.",
        SCHEMA_RULES.strip(),
        f"Objects: {tokens_line}",
        f"Question: {question}",
    ]
    if qtype == "query_color":
        base.append(
            "Answer with EXACTLY ONE WORD from this set: "
            + ", ".join(CLEVR_COLORS)
            + ". No sentences, no punctuation."
        )
    elif qtype == "exist":
        base.append("Answer with exactly 'Yes' or 'No'.")
    elif qtype == "count":
        base.append("Answer with a single non-negative integer.")
    else:
        base.append("Answer concisely.")
    return "\n".join(base)
