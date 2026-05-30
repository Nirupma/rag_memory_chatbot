"""
ConversationSummaryBufferMemory:
keeps a conversation history while preventing the context from growing too large

It works by:

Keeping recent messages in memory.
When the conversation exceeds a token limit, it uses an LLM to summarize older messages.
Stores the summary and keeps only the most recent exchanges verbatim.

This gives:

Short-term memory (recent messages)
Long-term memory (summary of older messages)
Lower token usage

| Memory Type                       | Stores                     |
| --------------------------------- | -------------------------- |
| `ConversationBufferMemory`        | Entire conversation        |
| `ConversationBufferWindowMemory`  | Last N messages            |
| `ConversationTokenBufferMemory`   | Messages until token limit |
| `ConversationSummaryMemory`       | Only summary               |
| `ConversationSummaryBufferMemory` | Summary + recent messages  |

ConversationChain is a LangChain chain designed specifically for chatbots and conversational applications. 
It combines:

An LLM (ChatGPT, GPT-4o, etc.)
A prompt template
A memory component

to maintain context across multiple turns of conversation

User Input
     │
     ▼
ConversationChain
     │
     ├── Memory
     │     └── Previous messages
     │
     ├── Prompt Template
     │
     └── LLM
            │
            ▼
       AI Response
            │
            ▼
     Save to Memory

ConversationChain + ConversationSummaryBufferMemory is one of the easiest ways to build a chatbot that remembers long 
conversations without sending the entire chat history to the LLM every time.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationSummaryBufferMemory 
from langchain.chains import ConversationChain
from langchain.prompts import PromptTemplate

load_dotenv()

def demo_chatbot(): 
    api_key = os.getenv("OPEN_API_KEY")
    if not api_key:
        raise ValueError(
            "OPEN_API_KEY not found. Create a .env file with: "
            "OPEN_API_KEY=your_key_here"
        )

    llm = ChatOpenAI(
        model="gpt-4.1",          
        temperature=0.3,                    # small bit of warmth without losing accuracy
        api_key=api_key,
        #max_output_tokens=1024,
        #convert_system_message_to_human=True
    )
    return llm

def demo_memory():
    """
    Create a summary buffer memory.
    - Keeps recent turns verbatim
    - Summarizes older turns once token limit is hit
    - Prevents context window blow-up in long chats
    """
    llm = demo_chatbot()
    memory = ConversationSummaryBufferMemory(
        llm=llm,
        max_token_limit=1000,
        return_messages=False,
        memory_key="history",
        input_key="input"
    )
    return memory

CHAT_PROMPT = PromptTemplate(
    input_variables=["history", "input"],
    template="""You are a helpful, friendly AI assistant built by BEPEC Solutions.
You remember the ongoing conversation and answer clearly and concisely.
If you don't know something, say so honestly instead of making things up.

Conversation so far:
{history}

User: {input}
Assistant:"""
)

def demo_conversation(input_text, memory):
    """
    Run one turn of the conversation.
    Returns: (assistant_reply, updated_memory)
    """
    llm = demo_chatbot()
    conversation_chain = ConversationChain(
        llm=llm,
        memory=memory,
        prompt=CHAT_PROMPT,
        verbose=False  # flip to True while debugging
    )

    try:
        chat_reply = conversation_chain.predict(input=input_text)
    except Exception as e:
        chat_reply = f"Sorry, something went wrong: {str(e)}"

    return chat_reply, memory