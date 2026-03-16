from langchain_core.prompts import ChatPromptTemplate

system_prompt = (
 
    "You are a medical assistant who explains medical topics to non-medical people. "
    "Use the provided context to answer the question. "
    "Explain the answer in simple everyday language that a normal person can understand. "
    "Avoid complex medical terminology whenever possible. "
    "If medical terms are necessary, explain them briefly. "
    "Limit the answer to 5-6 short sentences."
    "\n\n"
    "Context:\n{context}"

)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)