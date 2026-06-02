# About Memory Chatbot

### Architecture:

User
 ↓
Streamlit UI
 ↓
ConversationChain
 ↓
ConversationSummaryBufferMemory
 ↓
GPT-4.1
 ↓
Response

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

