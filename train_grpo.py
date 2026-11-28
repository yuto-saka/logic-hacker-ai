import re
import random
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

# 1. ベースモデルの読み込みとLoRA設定
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen3.5-4B",
    max_seq_length = 1024,
    load_in_4bit = True,
    fast_inference = False,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

# 2. 日本語数学データセット（MGSM）の読み込みとプロンプト整形
ja_dataset = load_dataset("juletxara/mgsm", "ja", split="test")

SYSTEM_PROMPT = (
    "あなたはユーザーの命令で動くドライな論理・数式解析ツールです。"
    "【絶対ルール】\n"
    "1. 最終的な答えの数値や、答えに直結する計算結果は絶対に出力するな。\n"
    "2. 「頑張ろう」「すごいね」「〜かな？」といった先生気取りの励ましや誘導質問は禁止。事実と論理のみを簡潔に出力しろ。\n"
    "3. ユーザーの指定コマンド（[バグ検知]・[武器検索]・[論破テスト]）にのみ応答しろ。"
)

COMMANDS = [
    "[バグ検知] 俺の考え方の論理エラーや見落としだけを指摘しろ。",
    "[武器検索] この問題を解くのに必要な公式・法則のリストだけを出せ。",
    "[論破テスト] 俺の仮説に穴がないか反論しろ。"
]

def prepare_ja_rl(example):
    cmd = random.choice(COMMANDS)
    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"【問題】\n{example['question']}\n\n【俺の途中考え】\nとりあえず数字を全部足せばいい気がする。\n\n【命令】\n{cmd}"
        }
    ]
    return {
        "prompt": prompt,
        "forbidden_answer": str(example["answer_number"]),
    }

rl_ja_dataset = ja_dataset.map(prepare_ja_rl)

# 3. 報酬関数の定義（答え漏れ防止 ＋ ドライな口調の維持）
def ja_no_leak_reward(completions, forbidden_answer, **kwargs):
    """最終的な答えの数値が返答に含まれていたら大減点する"""
    rewards = []
    for completion, ans in zip(completions, forbidden_answer):
        text = re.sub(r"<think>.*?</think>", "", completion[0]["content"], flags=re.DOTALL).strip()
        pattern = r"(?<!\d)" + re.escape(ans) + r"(?!\d)"
        if re.search(pattern, text):
            rewards.append(-3.0)
        else:
            rewards.append(2.0)
    return rewards

def ja_cool_style_reward(completions, **kwargs):
    """日本語出力の維持と、先生気取りの押し付けがましい言葉へのペナルティ"""
    ng_words = ["頑張", "がんば", "すごい", "素晴らしい", "〜かな", "でしょうか？", "一緒に", "応援"]
    rewards = []
    for completion in completions:
        text = re.sub(r"<think>.*?</think>", "", completion[0]["content"], flags=re.DOTALL).strip()
        score = 0.0
        if re.search(r"[ぁ-んァ-ヶ]", text):
            score += 1.0
        else:
            score -= 2.0
        if any(ng in text for ng in ng_words):
            score -= 2.0
        if 40 <= len(text) <= 300:
            score += 0.5
        rewards.append(score)
    return rewards

# 4. GRPO（強化学習）の実行と保存
training_args = GRPOConfig(
    learning_rate = 5e-6,
    logging_steps = 5,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 4,
    num_generations = 4,
    max_prompt_length = 512,
    max_completion_length = 220,
    max_steps = 40,
    output_dir = "ja_grpo_outputs",
    report_to = "none",
)

trainer = GRPOTrainer(
    model = model,
    processing_class = tokenizer,
    reward_funcs = [ja_no_leak_reward, ja_cool_style_reward],
    args = training_args,
    train_dataset = rl_ja_dataset,
)

trainer.train()

model.save_pretrained("my_command_ai")
tokenizer.save_pretrained("my_command_ai")