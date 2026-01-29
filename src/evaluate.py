from typing import List
from config import EvaluateConfig
import re


GROUNDNESS_PROMPT = """
        You are tasked with rating AI generated answers to questions posed by users.
        You will be presented a question, context used by the AI system to generate the answer and an AI generated answer to the question.
        In the input, the question will begin with ###Question, the context will begin with ###Context while the AI generated answer will begin with ###Answer.

        Evaluation criteria:
        The task is to judge the extent to which the metric is followed by the answer.
        1 - The metric is not followed at all
        2 - The metric is followed only to a limited extent
        3 - The metric is followed to a good extent
        4 - The metric is followed mostly
        5 - The metric is followed completely

        Metric:
        The answer should be derived only from the information presented in the context

        Instructions:
        1. First write down the steps that are needed to evaluate the answer as per the metric.
        2. Give a step-by-step explanation if the answer adheres to the metric considering the question and context as the input.
        3. Next, evaluate the extent to which the metric is followed.
        4. Use the previous information to rate the answer using the evaluaton criteria and assign a score.
    """

RELEVANCE_PROMPT = """
        You are tasked with rating AI generated answers to questions posed by users.
        You will be presented a question, context used by the AI system to generate the answer and an AI generated answer to the question.
        In the input, the question will begin with ###Question, the context will begin with ###Context while the AI generated answer will begin with ###Answer.

        Evaluation criteria:
        The task is to judge the extent to which the metric is followed by the answer.
        1 - The metric is not followed at all
        2 - The metric is followed only to a limited extent
        3 - The metric is followed to a good extent
        4 - The metric is followed mostly
        5 - The metric is followed completely

        Metric:
        Relevance measures how well the answer addresses the main aspects of the question, based on the context.
        Consider whether all and only the important aspects are contained in the answer when evaluating relevance.

        Instructions:
        1. First write down the steps that are needed to evaluate the context as per the metric.
        2. Give a step-by-step explanation if the context adheres to the metric considering the question as the input.
        3. Next, evaluate the extent to which the metric is followed.
        4. Use the previous information to rate the context using the evaluaton criteria and assign a score.
    """

USER_TEMPLATE = """
###Question
{question}

###Context
{context}

###Answer
{answer}
"""


def _parse_llm_json(raw_text:str)->dict:
    
    """
    Parse the judge llm to extract a numeric score between 1- 5 and ratain new text.
    """

    score = None

    patterns = [
        r"score\s*[:\-]?\s*([1-5])",
        r"rating\s*[:\-]?\s*([1-5])",
        r"([1-5])\s*/\s*5",
        r"\b([1-5])\b"
    ]

    for pattern in patterns:

        match = re.search(pattern, raw_text, re.IGNORECASE)
        if match:
            try:
                score = int(match.group(1))
                break
            except ValueError:
                continue
    
    return {
        'score':score,
        'raw_text': raw_text.strip()
    }





def evaluate_answer(question, answer, context, judge_llm):

    groundness_prompt = f"""[INST] {GROUNDNESS_PROMPT}

                        {USER_TEMPLATE.format(question=question, 
                                            context=context, 
                                            answer=answer)}
                        [/INST]"""

    relevance_prompt = f"""[INST] {RELEVANCE_PROMPT}

                        {USER_TEMPLATE.format(question=question, 
                                            context=context, 
                                            answer=answer)}
                        [/INST]"""

    response_1 = judge_llm(
        prompt=groundness_prompt,
        max_tokens = EvaluateConfig.MAX_TOKENS,
        top_p=EvaluateConfig.TOP_P, 
        temperature=EvaluateConfig.TEMPERATURE,
        stop=['INST'],
    )
    groundness_score = _parse_llm_json(response_1["choices"][0]["text"])

    response_2 = judge_llm(
        prompt=relevance_prompt,
        max_tokens = EvaluateConfig.MAX_TOKENS,
        top_p=EvaluateConfig.TOP_P, 
        temperature=EvaluateConfig.TEMPERATURE,
        stop=['INST'],
    )
    relevance_score = _parse_llm_json(response_2["choices"][0]["text"])

    return groundness_score, relevance_score



