from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from config import AnswerModelConfig, JudgeModelConfig


def create_answer_llm():

    model_path = hf_hub_download(
        repo_id=AnswerModelConfig.REPO_ID,
        filename=AnswerModelConfig.MODEL_FILE
    )

    return Llama(
        model_path=model_path,
        n_gpu_layers=AnswerModelConfig.GPU_LAYERS,
        n_ctx=AnswerModelConfig.CONTEXT_SIZE,
        n_batch=AnswerModelConfig.N_BATCHES,
    )

def create_judge_llm():

    model_path = hf_hub_download(
        repo_id=JudgeModelConfig.REPO_ID,
        filename=JudgeModelConfig.MODEL_FILE
    )

    return Llama(
        model_path=model_path,
        n_gpu_layers=JudgeModelConfig.GPU_LAYERS,
        n_ctx=JudgeModelConfig.CONTEXT_SIZE,
        n_batch=JudgeModelConfig.N_BATCHES,
    )




     