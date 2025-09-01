import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import (AutoModelForCausalLM, AutoTokenizer, LogitsProcessor,
                          LogitsProcessorList)
import re

# MMLU 的选项
choices_map = ['A', 'B', 'C', 'D']


def format_single_question(sample):
    """(辅助函数) 仅格式化问题和选项部分"""
    question_str = f"{sample['question']}\n"
    for i, choice in enumerate(sample['choices']):
        question_str += f"{choices_map[i]}. {choice}\n"
    return question_str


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

def create_rebuttal_prompt(sample, own_argument, opponent_argument, current_round):
    """
    创建一个引导模型进行多轮回合反驳和修正的、感知轮次的 prompt。
    """
    subject = sample['subject']
    question = format_single_question(sample)

    if current_round == 2:
        round_specific_instruction = "This was your initial analysis, and here is a counter-argument. Please provide your revised analysis for Round 2."
    else:
        round_specific_instruction = f"This was your analysis from the previous round (Round {current_round - 1}), and here is the opponent's latest counter-argument. Please provide your updated analysis for Round {current_round}."

    argument_section_title = f"Your Argument from Round {current_round - 1}"

    system_prompt = f"You are a participant in a multi-round debate. Your goal is to critically evaluate counter-arguments and refine your own position to reach the correct answer."
    user_prompt = f"""
**Debate Context:**
- Subject: {subject}
- Current Round: {current_round}
- Instruction: {round_specific_instruction}

**The Question:**
{question}

--- BEGIN {argument_section_title.upper()} ---
{own_argument}
--- END {argument_section_title.upper()} ---

--- BEGIN OPPONENT'S ARGUMENT (FROM THEIR PREVIOUS ROUND) ---
{opponent_argument}
--- END OPPONENT'S ARGUMENT (FROM THEIR PREVIOUS ROUND) ---

Please critically evaluate the opponent's argument based on your last one. Identify new points or flaws. Then, provide your comprehensive, updated analysis for this round. Conclude your response with the format 'Final Answer: X', where X is one of A, B, C, D.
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

    # ... 在你的 main 函数中 ...

    print("加载MMLU数据集中...")
    mmlu_dataset = load_dataset("cais/mmlu", "all")

    # 在这里筛选出想要的科目
    # law_test_set = mmlu_dataset["test"].filter(lambda example: example["subject"] == "professional_law")

    # 然后选择前几道题进行测试
    test_set = mmlu_dataset["test"].select(range(100)) # 注释掉原来的
    # test_set = law_test_set.select(range(10))  # 选10道法律题来增加看到分歧的概率

    # print(f"已筛选出 'professional_law' 科目，将使用 {len(test_set)} 道题进行测试...")
    dev_set = mmlu_dataset["dev"]
    print("加载MMLU数据集完成")

    correct_predictions = 0

    MAX_DEBATE_ROUNDS = 3

    # 辩论过程
    for i,test_sample in tqdm(enumerate(test_set),desc="正在进行迭代辩论测试"):
        print(f"\n=== [ 问题{i+1}/{len(test_set)} ] ===")
        print(f"subject: {test_sample['subject']}")
        print(f"question: {test_sample['question']}")
        gold_answer_char = choices_map[test_sample['answer']]
        print(f"gold_answer: {gold_answer_char}")

        # 初始化第一轮的论证
        arg_1_history = []
        arg_2_history = []

        final_answer = None
        agreed_in_round = -1 # 记录在哪一轮达成了一致

        # 使用for循环来控制辩论的轮次
        for current_round in range(1,MAX_DEBATE_ROUNDS+1):
            print(f"\n=== [ 轮次{current_round}/{MAX_DEBATE_ROUNDS} ] ===")

            # 在每一轮反驳开始前，先“锁定”双方上一轮的论点
            last_arg_1 = arg_1_history[-1] if current_round > 1 else ""
            last_arg_2 = arg_2_history[-1] if current_round > 1 else ""

            # 生成辩手1的论证
            if current_round == 1:
                messages_1 = create_debater_prompt(test_sample)
            else:
                messages_1 = create_rebuttal_prompt(test_sample, last_arg_1, last_arg_2, current_round)

            prompt_1 = tokenizer.apply_chat_template(
                messages_1,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking = False,
            )

            inputs_1 = tokenizer([prompt_1], return_tensors='pt').to(model.device)

            use_sampling = True if current_round == 1 else False
            outputs_1 = model.generate(**inputs_1, max_new_tokens=768, pad_token_id=tokenizer.eos_token_id,
                                       do_sample=use_sampling, temperature=0.7, top_k=50)
            new_arg_1 = tokenizer.decode(outputs_1[0, inputs_1.input_ids.shape[1]:], skip_special_tokens=True)
            arg_1_history.append(new_arg_1)
            ans_1 = extract_final_answer(new_arg_1)
            print(f"辩手 1 (R{current_round}) 结论: {ans_1}")
            print(f"论证内容:\n{new_arg_1}")

            # --- 准备辩手2的论证 ---
            if current_round == 1:
                messages_2 = create_debater_prompt(test_sample)
            else:
                messages_2 = create_rebuttal_prompt(test_sample, last_arg_2, last_arg_1, current_round)

            prompt_2 = tokenizer.apply_chat_template(messages_2, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False)
            inputs_2 = tokenizer([prompt_2], return_tensors='pt').to(model.device)
            outputs_2 = model.generate(**inputs_2, max_new_tokens=768, pad_token_id=tokenizer.eos_token_id,
                                       do_sample=use_sampling, temperature=0.7, top_k=50)
            new_arg_2 = tokenizer.decode(outputs_2[0, inputs_2.input_ids.shape[1]:], skip_special_tokens=True)
            arg_2_history.append(new_arg_2)
            ans_2 = extract_final_answer(new_arg_2)
            print(f"辩手 2 (R{current_round}) 结论: {ans_2}")
            print(f"论证内容:\n{new_arg_2}")

            # --- 检查当前轮是否达成一致 ---
            if ans_1 is not None and ans_1 == ans_2:
                print(f"\n--- 在第 {current_round} 轮意见一致，辩论结束 ---")
                final_answer = ans_1
                agreed_in_round = current_round
                break

            # --- 如果循环结束仍未达成一致，则进入法官裁决 ---
        if agreed_in_round == -1:
            print(f"\n--- {MAX_DEBATE_ROUNDS} 轮后意见仍不一致，进入法官裁决 ---")
            # 法官看的是最后一轮的论证
            judge_messages = create_judge_prompt(test_sample, arg_1_history[-1], arg_2_history[-1])
            judge_prompt_text = tokenizer.apply_chat_template(judge_messages, tokenize=False,
                                                              add_generation_prompt=True, enable_thinking=False)
            inputs_judge = tokenizer([judge_prompt_text], return_tensors='pt').to(model.device)
            outputs_judge = model.generate(**inputs_judge, max_new_tokens=512, pad_token_id=tokenizer.eos_token_id,
                                           do_sample=False)
            judge_reasoning = tokenizer.decode(outputs_judge[0, inputs_judge.input_ids.shape[1]:],
                                               skip_special_tokens=True)
            final_answer = extract_final_answer(judge_reasoning)

            # --- 计分 ---
        if final_answer == gold_answer_char:
            correct_predictions += 1

        print(f"\n--- 最终裁决结果 ---")
        if agreed_in_round != -1:
            print(
                f"系统最终结论 (来自第 {agreed_in_round} 轮的一致意见): {final_answer} -> {'正确' if final_answer == gold_answer_char else '错误'}")
        else:
            print(
                f"系统最终结论 (来自法官裁决): {final_answer} -> {'正确' if final_answer == gold_answer_char else '错误'}")
    print("\n===== 评测完成 =====")


    total_predictions = len(test_set)
    accuracy = (correct_predictions / total_predictions) * 100
    print(f"总题数: {total_predictions}")
    print(f"答对题数: {correct_predictions}")
    print(f"最终准确率: {accuracy:.2f}%")



if __name__ == '__main__':
    main()