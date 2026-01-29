from typing import List
from langchain.schema import Document

def _format_context(documents:List[Document])-> List[Document]:

    return  "\n\n".join(doc.page_content for doc in documents)

def _build_prompt(context:str, question:str)->str:
    return f"""
            You are an assistant that answers questions using ONLY the provided context.
            If the answer is not contained in the context, say "I don't know".

            Context:
            {context}

            Question:
            {question}

            Answer:
            """.strip()

def generate_answer(question:str, documents:List[Document], llm)-> str:
     
    context = _format_context(documents=documents)
    prompt = _build_prompt(context=context, question=question)

    response = llm(
        prompt=prompt,
        max_tokens=512,
        temperature=0,
        top_p=0.95,
     )
    return response['choices'][0]['text'].strip()