import os
import re
from datetime import datetime
from typing import Any, Optional
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

def accuracy_reward(completion, solution, **kwargs):
    
    def extract_answer(text):
        pattern = r'<answer>\s*(.*?)\s*</answer>'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return ""

    def normalize_number(num_str):
        # 模型对数值题答出非数字文本 (如 'A' / 'One ball') 是正常情况，返回 None 让
        # 调用处按 reward=0 处理即可；不打印，否则 rollout 下会刷屏。
        try:
            num_str = num_str.replace(',', '')
            return float(num_str)
        except (ValueError, TypeError):
            return None

    def wer(reference, hypothesis):
        ref_words = reference.split()
        hyp_words = hypothesis.split()
        m = len(ref_words)
        n = len(hyp_words)
        d = [[0]*(n+1) for _ in range(m+1)]
        for i in range(m+1):
            d[i][0] = i
        for j in range(n+1):
            d[0][j] = j
        for i in range(1, m+1):
            for j in range(1, n+1):
                if ref_words[i-1] == hyp_words[j-1]:
                    d[i][j] = d[i-1][j-1]
                else:
                    d[i][j] = 1 + min(d[i-1][j], d[i][j-1], d[i-1][j-1])
        return d[m][n] / max(1, m)


    def compute_rouge_score(reference, hypothesis, use_stemmer=True):
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=use_stemmer)
        scores = scorer.score(reference, hypothesis)
        average_fmeasure = (scores['rouge1'].fmeasure + scores['rouge2'].fmeasure + scores['rougeL'].fmeasure) / 3
        return average_fmeasure
    

    question_type = kwargs['problem_type']
    

    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    reward = 0

  
    try:
        output_ans = extract_answer(completion)
        gt_ans = extract_answer(solution)
        if question_type == "multiple choice":
            reward = 1.0 if output_ans.strip() == gt_ans.strip() else 0.0
        elif question_type == "numerical":
            gt_has_decimal = ("." in gt_ans) or ("," in gt_ans)
            out_has_decimal = ("." in output_ans) or ("," in output_ans)
            if gt_has_decimal != out_has_decimal:
                reward = 0.0
            else:
                gt_number = normalize_number(gt_ans)
                out_number = normalize_number(output_ans)
                if gt_number is None or out_number is None:
                    reward = 0.0
                else:
                    reward = 1.0 if round(gt_number, 2) == round(out_number, 2) else 0.0
        elif question_type == "OCR":
            error_rate = wer(gt_ans, output_ans)
            reward = 1 - error_rate
            reward = max(0.0, min(1.0, reward))
        elif question_type == "free-form":
            score = compute_rouge_score(gt_ans, output_ans)
            reward = max(0.0, min(1.0, score))
        elif question_type == "regression":
            gt_number = normalize_number(gt_ans)
            out_number = normalize_number(output_ans)
            if gt_number is None or out_number is None:
                reward = 0.0
            rel_diff = (abs(out_number - gt_number) + 1e-9) / (abs(gt_number) + 1e-9)
            rel_diff = min(1.0, max(0.0, rel_diff))
            reward = 1 - rel_diff
        else:
            reward = 0.0
    except Exception as e:
        print(f"Error in reward_fn for question_type '{question_type}': {e}")
        reward = 0.0

    
    if os.getenv("DEBUG_MODE") == "true":
        log_path = os.getenv("LOG_PATH")
        # local_rank = int(os.getenv("LOCAL_RANK", 0))
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\n")
            f.write(f"Content: {completion}\n")
            f.write(f"Solution: {solution}\n") 
    return reward


def format_reward(completion, **kwargs):
    """Reward function that checks if the completion has a specific format."""
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
    match = re.fullmatch(pattern, completion, re.DOTALL)
    return 1.0 if match else 0.0


def compute_score(
    solution_str: str,
    ground_truth: str,
    data_source='None',
    extra_info={},
    format_score: float = 0.1,
    reward_router_address: Optional[str] = None,
    reward_model_tokenizer: Any = None) -> float:
    return (1.0 - format_score) * accuracy_reward(solution_str, ground_truth, problem_type=extra_info.get("reward_model", {}).get("problem_type", None)) + format_score * format_reward(
        solution_str
    )

if __name__ == '__main__':
    solution_str =  "<answer> A </answer>"
    ground_truth = "<answer>A</answer>"
    print(compute_score(solution_str, ground_truth, extra_info={"reward_model":{"problem_type":"multiple choice"}}))
