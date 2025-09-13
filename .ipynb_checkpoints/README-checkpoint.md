hello 

由于我在开发的时候比较时间紧张，所以最开始的两种数学方法的代码都被覆盖了（很抱歉）。不过我认为可以适当展示部分代码即可（下面列出了我认为应该展示的`.py`文件路径）。

整体pipeline:
**Img** $\to$ **ViT**(Vision Transformer) $\to$ **Adapter**（提供了三种方案，分别是K-Means聚类，启发式方法 & 可学习的MLP） $\to$ **Prompt Engineering** $\to$ **LLMs**（这里是DeepSeek - text）

对于MLP-based adapter的训练代码 处于`./scripts/train_attr_heads`

对于ViT对images的Encoding代码在`./features/extract_features.py`

对于Prompt Engineering在`./prompting/builder.py` & `./prompting/templates.py`

对LLM（DeepSeek - text）API调用在`./llm/deepseek_text.py`

Evaluate代码在`./train/evaluate_vqa.py`

CLEVR数据集问题Example:

1. Count类型问题 

    Q: How many tiny brown rubber cubes are there?
    
    g.t.: 1

    images:
   
    ![1](./代表性QA&Images/count_download_2657.png)

2. Exist类型问题 

    Q: Is there any other thing that has the same shape as the small gray metallic thing?
    
    g.t.: yes

    images:
   
    ![1](./代表性QA&Images/exist_download_00078.png)


3. Query类型问题 

    Q: The large block to the left of the blue matte cylinder is what color?
    
    g.t.: green

    images:
   
    ![1](./代表性QA&Images/query_download_3096.png)