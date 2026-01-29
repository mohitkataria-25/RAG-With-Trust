from ingest import create_data_chunks, create_embedding
from retreive import create_retriever, create_vector_store
from generate import generate_answer
from models import create_answer_llm, create_judge_llm
from evaluate import evaluate_answer
from config import PipelineConfig

def initialize_pipeline(pdf_path:str = PipelineConfig.PDF_PATH, persist_directory:str = PipelineConfig.PERSIST_DIRECTORY)->dict:
    state = {}

    state['chunks'] = create_data_chunks(pdf_path=pdf_path)
    state['embedding'] = create_embedding()
    state['vector_store'] = create_vector_store(state['chunks'], embedding_model=state['embedding'], persist_directory=persist_directory,)
    state['retriever'] = create_retriever(state['vector_store'])
    state['answer_llm'] = create_answer_llm()
    state['judge_llm'] = create_judge_llm()

    return state
    

def run_pipeline (question:str, pipeline_state:dict)->dict:
    
    #define output dictionary
    run_summary = {}

    #extract relevant chunks from RAG
    relevant_documents = pipeline_state['retriever'].get_relevant_documents(question, k=3)

    #extract answer based using RAG
    answer = generate_answer(question=question, documents=relevant_documents, llm=pipeline_state['answer_llm'])

    #extract evaluation of the answer
    evaluation = evaluate_answer(question=question, answer=answer, context=relevant_documents, judge_llm=pipeline_state['judge_llm'])

    #build and return output 
    run_summary['question'] = question
    run_summary['answer'] = answer
    run_summary['evaluation'] = evaluation
    run_summary['documents'] = relevant_documents

    return run_summary


def run_retrieval_only(question:str, pipeline_state:dict, k:int = PipelineConfig.TOP_K)->dict:
    
    return pipeline_state['retriever'].get_relevant_documents(question, k=3)


