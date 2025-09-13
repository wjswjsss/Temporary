# multivqa/prompting/templates.py
# Update instructions/fewshots for object tokens
FEWSHOTS = [
    {
        "tokens": "obj_0[c:red,shape:round,size:small,shiny:no,bbox:x2y1x3y2,center:x2.5y1.5] obj_1[c:green,shape:elongated,size:small,shiny:yes,bbox:x5y1x6y2,center:x5.5y1.5]",
        "q": "How many red objects?",
        "a": "1",
    },
    {
        "tokens": "obj_0[c:green,shape:round,size:small,shiny:no,bbox:x1y0x2y0,center:x1.5y0.0]",
        "q": "Are there any green objects?",
        "a": "Yes",
    },
    {
        "tokens": "obj_0[c:blue,shape:round,size:small,shiny:yes,bbox:x3y3x3y3,center:x3.0y3.0] obj_1[c:blue,shape:round,size:small,shiny:yes,bbox:x4y3x4y4,center:x4.0y3.5]",
        "q": "What color is the object?",
        "a": "blue",
    },
]
INSTRUCTIONS = """You are given object tokens extracted from an image.
Each token has fields: c:<basic_color>, shape:<round/square/elongated>, size:<tiny/small/medium/large>, shiny:<yes/no>, a bounding box and a center (on a patch grid).
Rules:
- "How many <color>": count tokens whose c matches that color.
- Yes/No about a color: "Yes" if any token with c:<color> exists; else "No".
- "What color": answer the color c of the relevant token(s). If multiple, use the most frequent.
- Left/Right/Top/Bottom relations are based on centers: smaller x → more left; smaller y → more top.
Output only the final answer as a single token (number, 'Yes'/'No', or a single color)."""

# multivqa/prompting/templates.py
# FEWSHOTS = [
#     {
#         "tokens": "v_12[x3y1,cr3cg0cb0,cname:red] v_87[x3y1,cr3cg0cb0,cname:red] v_5[x0y2,cr0cg0cb3,cname:blue]",
#         "q": "How many red objects?",
#         "a": "2"
#     },
#     {
#         "tokens": "v_21[x1y0,cr0cg3cb0,cname:green] v_22[x2y0,cr0cg3cb0,cname:green]",
#         "q": "Are there any green objects?",
#         "a": "Yes"
#     },
#     {
#         "tokens": "v_33[x2y2,cr0cg0cb3,cname:blue]",
#         "q": "What color is the object?",
#         "a": "blue"
#     }
# ]

# INSTRUCTIONS = """You are given discretized visual tokens and a question.
# Each token format: v_<code>[x<xb>y<yb>,cr<r>cg<g>cb<b>,cname:<basic_color>]
# - Use cname:<color> as the primary color signal (e.g., red/green/blue/yellow/...).
# - For 'how many <color>': count tokens whose cname matches that color word.
# - For yes/no about a color: answer Yes if any token's cname matches; else No.
# - For 'what color': answer with the most frequent cname among relevant tokens.
# Answer concisely (one number or one word like 'red', 'green')."""
