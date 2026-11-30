
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks, model) -> str:

    rules = """
    1. Answer using ONLY the Retrieved Policy Information above. Do not use outside knowledge or assumptions.
    2. Answer the question that was asked, directly and concisely, starting with the answer itself.
    3. Quote amounts, times, deadlines and limits exactly as written, and name the property or rate plan they apply to.
    4. Include any conditions, exceptions or approvals that apply to the answer (for example "subject to availability").
    5. If the retrieved information covers only part of the question, answer the part it covers. Mention a missing detail only if the question asked for it. Never state that the documents contain no other conditions or exceptions, because the retrieved text is only a selection of the documents.
    6. If the retrieved information does not contain the answer, say: "The retrieved policy documents do not cover this. Manual lookup or escalation is recommended." Do not guess.
    7. If two pieces of retrieved information conflict, say so and do not choose one silently.
    8. Do not promise refunds, exceptions or outcomes that the policy does not state.
    9. Write for hotel staff in plain English, in a few short sentences or a short list.
    """

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
