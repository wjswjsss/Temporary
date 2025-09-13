# PATCH: multivqa/scripts/test_deepseek_text.py
# Use the real prompt builder so the test mirrors evaluation behavior.

from multivqa.llm.deepseek_text import generate
from multivqa.prompting.builder import build_vqa_prompt

def main():
    tokens_line = "v_1[x0y0,cr3cg0cb0,cname:red] v_2[x1y0,cr0cg3cb0,cname:green]"
    question = "How many red objects?"
    prompt = build_vqa_prompt(tokens_line, question, fewshots=2)
    ans = generate(prompt)
    print("API reply:", ans)  # should be just "1"

if __name__ == "__main__":
    main()
