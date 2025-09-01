import re
import string
import subprocess

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM,AutoTokenizer,LogitsProcessor,LogitsProcessorList
import evaluate
import json

def build_chat_messages(test_sample, dev_samples):
    # 1. 使用 "system" role 来设置全局引导语
    system_prompt = "The following are trivia question with their answers. You can only answer the result directly without any other content"
    messages = [{"role": "system", "content": system_prompt}]

    # 2. 将每个 few-shot 示例构造成一次 user-assistant 对话
    for dev_sample in dev_samples:
        user_content = f"Question:{dev_sample['question']}\nAnswer:"
        assistant_content = dev_sample['answer']['value']
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": assistant_content})

    # 3. 拼接最终需要模型回答的测试题作为最后一轮 "user" 输入
    final_user_content = f"Question:{test_sample['question']}\nAnswer:"
    messages.append({"role": "user", "content": final_user_content})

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

    print("加载TriviaQA数据集中...")
    triviaqa_dataset = load_dataset("trivia_qa", "rc.nocontext")

    # triviaqa_dataset["test"]是不公开的
    test_set = triviaqa_dataset["validation"].select(range(1000))
    dev_set = triviaqa_dataset["train"].select(range(5))

    print("加载TriviaQA数据集完成")

    print("开始进行评测...")

    predictions = {}

    # dev_set是一个huggingface Dataset对象
    # 只要可以迭代，那么就可以使用列表推导式获取信息
    dev_samples = [sample for sample in dev_set]

    for test_sample in tqdm(test_set,desc="正在评测Test集"):
        messages = build_chat_messages(test_sample, dev_samples)

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            # 在对话末尾自动添加一个“用于生成”的提示符（generation prompt），告诉模型该从哪里开始生成回答。
            add_generation_prompt=True,
            enable_thinking=False
        )

        inputs = tokenizer([text], return_tensors='pt').to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            # 设置一个特殊的 token 进行 padding
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )
        # inputs["input_ids"].shape[1]表示一个句子的长度，即 token 的数量
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        model_answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # 获取所有的正确答案
        gold_answers = test_sample['answer']['aliases']


        # 输出问题，模型答案，正确答案
        print(f"问题:{test_sample['question']}\n答案:{model_answer}\n正确答案:{gold_answers}\n")

        question_id = test_sample['question_id']
        predictions[question_id] = model_answer

    print("评测完成")

    # 将预测结果保存到 predictions.json 文件中
    with open("predictions.json", "w",encoding="utf-8") as f:
        json.dump(predictions, f)

    print("预测结果已保存到 predictions.json 文件")

    # 准备正确的答案文件 gold_answers.json

    gold_answers_data = {
        "version": "1.1",  # 添加 version 键
        "data": [
            {
                "paragraphs": [
                    {
                        "qas": [
                            {
                                "answers": [
                                    {"text": ans, "answer_start": 0} for ans in test_sample['answer']['aliases']
                                ],
                                "question": test_sample["question"],
                                "id": test_sample["question_id"]
                            }
                        ]
                    }
                ]
            } for test_sample in test_set
        ]
    }



    with open("gold_answers.json", "w",encoding="utf-8") as f:
        json.dump(gold_answers_data, f,indent=4)

    print("正确的答案已保存到 gold_answers.json 文件")

    # 调用官方评估脚本进行评估
    print("\n--运行官方评估脚本--")


    try :
        result = subprocess.run(
            ["python", "evaluate_squad.py", "gold_answers.json", "predictions.json"],
            capture_output=True,
            text=True,
            check=True
        )
        print("评估结果：")
        print(result.stdout)
        print("-----------------")
    except subprocess.CalledProcessError as e:
        # 捕获更具体的错误信息，e.stderr 包含了脚本的错误输出
        print(f"官方评估脚本运行失败，返回码: {e.returncode}")
        print(f"标准错误输出 (stderr):")
        print(e.stderr)
        print("-----------------")
    except FileNotFoundError:
        print("错误: 找不到 evaluate_squad.py 文件。请确保该文件存在于当前工作目录。")
    except Exception as e:
        print(f"运行脚本时发生未知错误: {e}")



if __name__ == '__main__':
    main()
