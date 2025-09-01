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
    # 将数据集加载和变量定义放在 main 函数内部
    mmlu_dataset = load_dataset("cais/mmlu", "all")
    test_set = mmlu_dataset["test"].select(range(100))
    dev_set = mmlu_dataset["dev"]
    print("加载MMLU数据集完成")

    print("开始进行评测...")
    correct_predictions = 0

    dev_samples_by_subject = {}
    for sample in tqdm(dev_set, desc="正在预处理Dev集"):
        subject = sample['subject']
        if subject not in dev_samples_by_subject:
            dev_samples_by_subject[subject] = []
        dev_samples_by_subject[subject].append(sample)

    for subject in dev_samples_by_subject:
        dev_samples_by_subject[subject] = dev_samples_by_subject[subject][:5]

    for test_sample in tqdm(test_set, desc="正在评测Test集"):
        subject = test_sample['subject']
        dev_samples = dev_samples_by_subject[subject]

        # 使用修正后的函数构建 messages
        messages = build_chat_messages(test_sample, dev_samples)

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            # 对于选择题，关闭思考模式是正确的选择
            enable_thinking=False
        )

        inputs = tokenizer([text], return_tensors='pt').to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            pad_token_id=tokenizer.eos_token_id,
            logits_processor=logits_processor,
            do_sample=False,
        )

        response_token_id = outputs[0][-1]
        model_answer_char = tokenizer.decode(response_token_id).strip()
        gold_answer_char = choices_map[test_sample['answer']]

        if model_answer_char == gold_answer_char:
            correct_predictions += 1

    print("评测完成")
    # 直接用 len(test_set) 作为总数
    total_predictions = len(test_set)
    accuracy = (correct_predictions / total_predictions) * 100
    print("\n评测完成！")
    print(f"总题数: {total_predictions}")
    print(f"答对题数: {correct_predictions}")
    print(f"准确率: {accuracy:.2f}%")


if __name__ == '__main__':
    main()