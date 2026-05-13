from langchain_groq import ChatGroq
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

# {context} is replaced with the document chunks retrieved by FAISS.
# {question} is replaced with the user's actual question.
SYSTEM_PROMPT = """You are a helpful assistant. Use the retrieved context from documents to answer the question.
If the answer isn't in the context, say so clearly — do not make things up.
If the user asks a follow-up question, use the chat history to understand what they're referring to.

Context:
{context}"""

def build_chain(vectorstore):
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        max_tokens=1024
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    # Fetches the 4 most semantically similar chunks each time.
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    # On each .invoke() call: retrieve chunks → format the prompt → call the LLM → store in memory.
    # return_source_documents=True means result includes the chunks used, so sources can be shown in the UI.
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": PromptTemplate(
            input_variables=["context", "question"],
            template=SYSTEM_PROMPT + "\n\nQuestion: {question}\n\nAnswer:"
        )}
    )
