import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import (AutoModelForCausalLM, AutoTokenizer, LogitsProcessor,
                          LogitsProcessorList)

# MMLU 的选项
choices_map = ['A', 'B', 'C', 'D']


def format_single_question(sample):
    """(辅助函数) 仅格式化问题和选项部分"""
    question_str = f"{sample['question']}\n"
    for i, choice in enumerate(sample['choices']):
        question_str += f"{choices_map[i]}. {choice}\n"
    return question_str


# 构建标准的 few-shot 对话 messages
def build_chat_messages(test_sample, dev_samples):
    """
    为 few-shot 构建一个符合 Chat Template 标准的 messages 列表。
    每个示例都是一次完整的 user-assistant 对话。
    """
    subject = test_sample['subject']

    # 1. 使用 "system" role 来设置全局引导语
    system_prompt = f"The following are multiple choice questions (with answers) about {subject}."
    messages = [{"role": "system", "content": system_prompt}]

    # 2. 将每个 few-shot 示例构造成一次 user-assistant 对话
    for dev_sample in dev_samples:
        user_content = format_single_question(dev_sample) + "Answer:"
        assistant_content = choices_map[dev_sample['answer']]
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": assistant_content})

    # 3. 拼接最终需要模型回答的测试题作为最后一轮 "user" 输入
    final_user_content = format_single_question(test_sample) + "Answer:"
    messages.append({"role": "user", "content": final_user_content})

    return messages

def create_debater_prompt(sample):
    """
    创建一个引导模型进行思考和论证的 prompt。
    """
    subject = sample['subject']
    question = format_single_question(sample) # 复用你已经写好的问题格式化函数

    # 这是引导辩手 Agent 思考的指令
    system_prompt = f"You are a helpful assistant. Please think step by step to answer the following multiple-choice question about {subject}."
    user_prompt = f"""
Here is the question:
{question}
Please analyze each option and provide a concise, step-by-step reasoning. Your entire response should be under 300 tokens(Important). Conclude your answer with the format 'Final Answer: X', where X is one of A, B, C, D.
"""
    # 同样遵循 Chat Template 的格式
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    return messages

import re # 确保在文件顶部导入 re 模块

def extract_final_answer(generated_text):
    """
    从模型生成的完整文本中提取最终答案。
    例如，从 '...所以B是正确的. Final Answer: B' 中提取 'B'。
    """
    # 使用正则表达式来更稳健地匹配
    # 'Final Answer:' 后面可能跟有空格
    match = re.search(r"Final Answer:\s*([A-D])", generated_text)
    if match:
        return match.group(1)
    return None # 如果找不到，返回 None

class EosForcedLogitsProcessor(LogitsProcessor):
    def __init__(self, allowed_token_ids):
        self.allowed_token_ids = allowed_token_ids

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # torch.full_like(scores, ...): 创建一个和scores张量形状完全一样的新张量mask。如果scores有15万个分数，mask也就有15万个位置。
        # 使用负无穷进行填充，安检员视角: “在我开始检查之前，我先假设所有人都不合格！我给词汇表里的每一个词都盖上一个‘拒绝’的印章（负无穷分）。”
        mask = torch.full_like(scores, -float("inf"))
        # 这里将allowed_token对应的位置全部设置为0，之后与scores相加即可，目前的逻辑是一次处理一个样本，所以mask和score的形状都是[1,vocab_size]
        mask[:, self.allowed_token_ids] = 0
        return scores + mask

def create_judge_prompt(sample, argument_1, argument_2):
    """
    创建引导法官进行综合评判的 prompt。
    """
    subject = sample['subject']
    question = format_single_question(sample) # 复用你写好的问题格式化函数

    # 这是引导法官 Agent 的指令
    system_prompt = f"You are an impartial judge. Your task is to evaluate the arguments of two assistants and determine the correct answer for the following multiple-choice question about {subject}."
    user_prompt = f"""
Here is the multiple-choice question:
{question}

Here is the analysis from Assistant 1:
--- BEGIN ASSISTANT 1 ARGUMENT ---
{argument_1}
--- END ASSISTANT 1 ARGUMENT ---

Here is the analysis from Assistant 2:
--- BEGIN ASSISTANT 2 ARGUMENT ---
{argument_2}
--- END ASSISTANT 2 ARGUMENT ---

Please carefully evaluate both arguments, consider the original question, and provide your final judgment. First, provide a step-by-step reasoning for your decision, explaining which assistant is more convincing and why, or if you have a different conclusion. Then, conclude with the format 'Final Answer: X', where X is one of A, B, C, D.
Remember that your entire response should be under 300 tokens.(Important)
"""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    return messages

def main():
    print("加载模型中...")
    model_id = "Qwen/Qwen3-14B"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,  # 推荐使用 bfloat16
        device_map="auto",
    )
    model.eval()
    print("加载模型完成")

    # 准备LogitsProcessor
    allowed_tokens = ['A', 'B', 'C', 'D', ' A', ' B', ' C', ' D']
    allowed_tokens_ids = [tokenizer.encode(token, add_special_tokens=False)[0] for token in allowed_tokens]
    allowed_tokens_ids = list(set(allowed_tokens_ids))
    print(f"允许的token id: {allowed_tokens_ids}")

    # 这一段代码的详细解释

    # 最内层：EosForcedLogitsProcessor(allowed_tokens_ids)：创建一个 LogitsProcessor，用于强制模型生成指定的 token。
    # “聘请”一位名叫 EosForcedLogitsProcessor 的裁判，并交给他一份写着“只允许A、B、C、D进球”的规则书。

    # 中间层：[...] (一个Python列表)：把我们刚刚创建的那个裁判对象，放进了一个列表里。现在这个列表里只有一个元素，就是我们自定义的裁判。
    # 为什么：Hugging Face的框架设计得非常有扩展性。它允许你同时使用多个不同的裁判。比如，你可能想：一个裁判禁止模型输出相同的话，一个模型只输出特定词汇等
    # 这是在准备一份“上场裁判名单”，即使今天只有一位裁判执勤，也需要把他的名字写在这份名单上。

    # 最外层：LogitsProcessorList(...)：是Hugging Face transformers 库提供的一个官方“裁判管理器”类。
    # 它接收我们刚刚准备好的那个“裁判名单”（也就是那个列表），然后把它自己变成一个更高层级的、统一的管理者。
    # 这是任命一位“裁判长” (LogitsProcessorList)，然后把今天的“裁判名单”交给他。比赛时，主办方 (model.generate) 只会和这位“裁判长”沟通，由裁判长再去指挥他手下的每一位裁判按顺序工作。
    logits_processor = LogitsProcessorList([EosForcedLogitsProcessor(allowed_tokens_ids)])


    print("加载MMLU数据集中...")
    mmlu_dataset = load_dataset("cais/mmlu", "all")

    # 在这里筛选出想要的科目--这个主题比较负责，能够展示出Model debate的能力
    law_test_set = mmlu_dataset["test"].filter(lambda example: example["subject"] == "professional_law")

    # 然后选择前几道题进行测试
    # test_set = mmlu_dataset["test"].select(range(5)) # 注释掉原来的
    test_set = law_test_set.select(range(10))  # 选10道法律题来增加看到分歧的概率

    print(f"已筛选出 'professional_law' 科目，将使用 {len(test_set)} 道题进行测试...")

    # ... 后续的代码完全不需要改变 ...
    dev_set = mmlu_dataset["dev"]
    print("加载MMLU数据集完成")

    correct_predictions = 0

    # 辩论过程
    for i,test_sample in tqdm(enumerate(test_set)):
        print(f"\n=== [ 问题{i+1}/{len(test_set)} ] ===")
        print(f"subject: {test_sample['subject']}")
        print(f"question: {test_sample['question']}")
        gold_answer_char = choices_map[test_sample['answer']]
        print(f"gold_answer: {gold_answer_char}")

        # 辩手1发言
        print("\n 辩手1正在生成论证")

        # 1. 创建辩手1的prompt
        debater_1_messages = create_debater_prompt(test_sample)

        # 2. 应用聊天模版
        prompt_1_text = tokenizer.apply_chat_template(
            debater_1_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking = False,
        )

        # 3. 生成论证

        inputs_1 = tokenizer([prompt_1_text], return_tensors='pt').to(model.device)

        outputs_1 = model.generate(
            **inputs_1,
            max_new_tokens=1024, # 给足充分的思考空间
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            # 温度调低会给高概率词加权重，使得模型倾向于生成更可能，更“安全”的答案
            temperature=0.7,

            # top_p和top_k选择更小的子集进行筛选
            top_p=0.95,
            top_k=50,
        )

        # 4. 解码并提取答案
        argument_1_text = tokenizer.decode(outputs_1[0],skip_special_tokens=True)
        # 只关心生成的部分，所以把prompt从输出中去掉
        argument_1_only = argument_1_text[len(prompt_1_text):]
        answer_1 = extract_final_answer(argument_1_only)
        print(f"辩手 1 的论证: {argument_1_only}")
        print(f"辩手 1 的结论: {answer_1}")

        # --- 辩手 2 发言 ---
        print("\n辩手 2 正在生成论证...")
        # 对于这个简单的辩论模式，两个辩手使用完全相同的设置
        # 在更复杂的模式中，可能会给他们不同的system prompt（例如，一个更激进，一个更保守）
        debater_2_messages = create_debater_prompt(test_sample)
        prompt_2_text = tokenizer.apply_chat_template(
            debater_2_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking = False,
        )
        inputs_2 = tokenizer([prompt_2_text], return_tensors='pt').to(model.device)
        outputs_2 = model.generate(
            **inputs_2,
            max_new_tokens=1024,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            # 温度调低会给高概率词加权重，使得模型倾向于生成更可能，更“安全”的答案
            temperature=0.7,
            # top_p和top_k选择更小的子集进行筛选
            top_p=0.95,
            top_k=50,
        )
        argument_2_text = tokenizer.decode(outputs_2[0], skip_special_tokens=True)
        argument_2_only = argument_2_text[len(prompt_2_text):]
        answer_2 = extract_final_answer(argument_2_only)
        print(f"辩手 2 的论证: {argument_2_only}")
        print(f"辩手 2 的结论: {answer_2}")

        # 检查两位辩手的答案是否有效（不为None）且完全一致

        print("\n--- 辩手意见汇总 ---")
        print(f"辩手 1 的结论: {answer_1}")
        print(f"辩手 2 的结论: {answer_2}")
        if answer_1 is not None and answer_1 == answer_2:
            print("\n--- 辩手意见一致，跳过法官环节 ---")
            final_answer = answer_1
            # 可以创建一个简单的字符串作为法官理由，以保持数据结构一致
            judge_reasoning = "Skipped due to agreement between debaters."

        else:
            # 如果意见不一致，或者有任何一个辩手未能给出明确答案，则进入法官环节
            print("\n--- 辩手意见不一，进入法官裁决 ---")


            # 1. 创建法官的Prompt
            judge_messages = create_judge_prompt(test_sample, argument_1_only, argument_2_only)
            # 2. 应用聊天模版
            judge_prompt_text = tokenizer.apply_chat_template(
                judge_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False  # 确保这里也设置了
            )
            # 3. 生成最终裁决
            inputs_judge = tokenizer([judge_prompt_text], return_tensors='pt').to(model.device)
            outputs_judge = model.generate(
                **inputs_judge,
                max_new_tokens=1024,  # 保持足够的空间
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False,
            )
            # 4. 解码并提取答案
            judge_reasoning = tokenizer.decode(outputs_judge[0, inputs_judge.input_ids.shape[1]:],
                                               skip_special_tokens=True)
            final_answer = extract_final_answer(judge_reasoning)


        # --- 计分和最终打印环节保持不变 ---
        # (因为无论是否跳过法官，最终都会得到 final_answer 和 judge_reasoning)
        if final_answer == gold_answer_char:
            correct_predictions += 1

        print(f"\n--- 最终裁决 ---")
        print(f"法官/系统最终结论: {final_answer} -> {'正确' if final_answer == gold_answer_char else '错误'}")
        print(f"裁决理由: {judge_reasoning}")

    print("\n===== 评测完成 =====")
    total_predictions = len(test_set)
    accuracy = (correct_predictions / total_predictions) * 100
    print(f"总题数: {total_predictions}")
    print(f"答对题数: {correct_predictions}")
    print(f"最终准确率: {accuracy:.2f}%")



if __name__ == '__main__':
    main()