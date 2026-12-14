"""
Advanced RAG Pipeline

Steps:
1. Condense follow-up questions using chat history (conversational memory).
2. Generate multiple search queries to improve document retrieval.
3. Perform hybrid retrieval using keyword and semantic search.
4. Combine retrieval results using Reciprocal Rank Fusion (RRF).
5. Rerank retrieved documents using a cross-encoder.
6. Generate grounded answers with inline citations [1], [2].
7. Include document filenames and page numbers in citations.
"""

# Import JSON module to parse JSON responses from the LLM
import json

# Import regular expressions for extracting JSON and processing responses
import re

# Import custom LLM module for interacting with the language model
import llm

# Import HybridRetriever for keyword and semantic document retrieval
from retriever import HybridRetriever


# ---------------------------------------------------------
# SYSTEM PROMPT 1: FOLLOW-UP QUESTION CONDENSATION
# ---------------------------------------------------------

# Converts a follow-up question into a standalone question.
# Uses previous conversation history to understand the context.
# If the question is already independent, returns it unchanged.

REWRITE_SYS = (
    "You rewrite follow-up questions into standalone questions using the chat history. "
    "Return ONLY the rewritten question. If already standalone, return it unchanged."
)


# ---------------------------------------------------------
# SYSTEM PROMPT 2: MULTI-QUERY GENERATION
# ---------------------------------------------------------

# Generates multiple alternative search queries.
# Uses synonyms, different wording, and important keywords.
# Returns the queries in JSON list format.

MULTI_SYS = (
    "Generate {n} different search queries that would help find the answer to the user's "
    "question in a document. Vary wording and use synonyms/key terms. "
    "Return ONLY a JSON list of strings."
)


# ---------------------------------------------------------
# SYSTEM PROMPT 3: ANSWER GENERATION WITH DOCUMENT CONTEXT
# ---------------------------------------------------------

# The LLM generates answers using retrieved document chunks.
# Each document chunk has a citation number.
#
# Rules:
# - Answer using the provided document context.
# - Include inline citations such as [1], [2].
# - If the answer is unavailable in documents, return NOT_FOUND:.
# - For NOT_FOUND responses, use general knowledge.
# - Never invent citations or unsupported facts.

ANSWER_SYS = """You are a helpful assistant. Use the numbered context from the user's documents.
Rules:
- If the context contains the answer, answer from it and cite sources inline like [1], [2].
- If the context does NOT contain the answer, start your reply with exactly NOT_FOUND: and then
  give a short, simple answer (1-3 sentences) from your general knowledge.
  If you don't know (for example a private person's name), say so briefly and ask for more context.
- Never put [n] citations in a NOT_FOUND answer. Never invent facts.

CONTEXT:
{context}"""


# ---------------------------------------------------------
# SYSTEM PROMPT 4: ANSWERING WITHOUT DOCUMENTS
# ---------------------------------------------------------

# Used when no relevant documents are retrieved.
# The LLM provides a short general answer.
# If it does not know the answer, it should say so.

NO_DOCS_SYS = (
    "You are a helpful assistant. Give a short, simple answer (1-3 sentences). "
    "If you don't know, say so briefly and ask for more context. Never invent facts."
)


# =========================================================
# CLASS: RAGPipeline
# =========================================================

class RAGPipeline:

    # -----------------------------------------------------
    # INITIALIZATION
    # -----------------------------------------------------

    def __init__(self, store, retriever=None):

        # Store contains uploaded documents and their embeddings
        self.store = store

        # Initialize HybridRetriever if a retriever is not provided
        # HybridRetriever performs keyword and semantic search
        self.retriever = retriever or HybridRetriever(store)

        # Store previous user questions and assistant answers
        # This enables conversational memory
        self.history: list[dict] = []


    # -----------------------------------------------------
    # RESET CONVERSATION HISTORY
    # -----------------------------------------------------

    def reset(self):

        # Clear previous conversation messages
        self.history = []


    # -----------------------------------------------------
    # STEP 1: CONDENSE FOLLOW-UP QUESTION
    # -----------------------------------------------------

    def _condense(self, question: str) -> str:

        # If there is no previous conversation,
        # return the original question
        if not self.history:
            return question

        # Get the last 6 conversation messages
        # Limit each message to 400 characters
        hist = "\n".join(
            f"{m['role']}: {m['content'][:400]}"
            for m in self.history[-6:]
        )

        # Create a prompt containing conversation history
        # and the latest follow-up question
        prompt = (
            f"Chat history:\n{hist}\n\n"
            f"Follow-up question: {question}"
        )

        try:

            # Ask the LLM to convert the follow-up question
            # into a standalone question
            return (
                llm.chat(
                    REWRITE_SYS,
                    [{"role": "user", "content": prompt}],
                    0.0
                ) or question
            )

        except Exception:

            # If question rewriting fails,
            # use the original question
            return question


    # -----------------------------------------------------
    # STEP 2: MULTI-QUERY EXPANSION
    # -----------------------------------------------------

    def _multi_query(self, question: str, n: int = 3) -> list[str]:

        try:

            # Ask the LLM to generate n alternative search queries
            raw = llm.chat(
                MULTI_SYS.format(n=n),
                [{"role": "user", "content": question}],
                0.4
            )

            # Extract JSON list from the LLM response
            # re.S allows the regular expression to match
            # across multiple lines
            match = re.search(r"\[.*\]", raw, re.S)

            # Convert extracted JSON text into a Python list
            variants = json.loads(match.group(0)) if match else []

            # Return original question + generated search queries
            # Keep only string values and limit generated queries to n
            return [question] + [
                v for v in variants if isinstance(v, str)
            ][:n]

        except Exception:

            # If query generation fails,
            # continue with the original question
            return [question]


    # -----------------------------------------------------
    # STEP 3: MAIN RAG ASK FUNCTION
    # -----------------------------------------------------

    def ask(
        self,
        question: str,
        top_k: int = 5,
        use_multi_query: bool = True,
        source: str | None = None
    ) -> dict:

        # Convert the follow-up question into a standalone question
        standalone = self._condense(question)

        # Generate multiple search queries if enabled
        # Otherwise, use only the standalone question
        queries = (
            self._multi_query(standalone)
            if use_multi_query
            else [standalone]
        )

        # Retrieve relevant document chunks using HybridRetriever
        #
        # Internally, the retriever may perform:
        # - BM25 keyword search
        # - Vector similarity search
        # - Reciprocal Rank Fusion (RRF)
        # - Cross-encoder reranking
        #
        # top_k controls the number of final retrieved documents
        # source optionally filters retrieval by document filename
        docs = self.retriever.retrieve(
            queries,
            standalone,
            top_k,
            source
        )

        # Prepare conversation messages for the LLM
        # Include the last 6 messages and the current question
        msgs = self.history[-6:] + [
            {"role": "user", "content": standalone}
        ]

        # Track whether the answer was not found in documents
        not_found = False

        # -------------------------------------------------
        # CASE 1: NO DOCUMENTS RETRIEVED
        # -------------------------------------------------

        if not docs:

            # Ask the LLM to answer using general knowledge
            # because no relevant document chunks were retrieved
            answer = llm.chat(
                NO_DOCS_SYS,
                msgs,
                0.3
            )

            # Mark the answer as not found in uploaded documents
            not_found = True

        # -------------------------------------------------
        # CASE 2: RELEVANT DOCUMENTS RETRIEVED
        # -------------------------------------------------

        else:

            # Combine retrieved document chunks into one context
            #
            # Each chunk contains:
            # [1] = citation number
            # source = document filename
            # page = document page number
            # text = retrieved document content
            context = "\n\n".join(
                f"[{i}] ({d['meta']['source']}, page {d['meta']['page']})\n{d['text']}"
                for i, d in enumerate(docs, 1)
            )

            # Generate an answer using the retrieved document context
            # The LLM should cite the relevant chunks using [1], [2], etc.
            answer = llm.chat(
                ANSWER_SYS.format(context=context),
                msgs,
                0.2
            )

            # Check whether the LLM indicates that the answer
            # was not found in the uploaded documents
            if answer.lstrip().upper().startswith("NOT_FOUND"):

                # Mark the answer as not found in documents
                not_found = True

                # Remove NOT_FOUND prefix from the response
                answer = re.sub(
                    r"^\s*NOT_FOUND:?\s*",
                    "",
                    answer,
                    flags=re.I
                )

        # -------------------------------------------------
        # STEP 4: HANDLE NOT-FOUND ANSWERS
        # -------------------------------------------------

        if not_found:

            # Clearly indicate that the answer is based
            # on general knowledge rather than uploaded documents
            answer = (
                "ℹ️ *Not found in your documents. General answer:*\n\n"
                + answer
            )

            # Remove irrelevant retrieved sources from the output
            docs = []

        # -------------------------------------------------
        # STEP 5: UPDATE CONVERSATION HISTORY
        # -------------------------------------------------

        # Save the original user question and assistant answer
        # for future follow-up questions
        self.history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer}
        ]

        # -------------------------------------------------
        # STEP 6: RETURN FINAL RESULT
        # -------------------------------------------------

        # Return answer, rewritten question, search queries,
        # and retrieved document sources
        return {
            "answer": answer,
            "standalone_question": standalone,
            "queries": queries,
            "sources": docs
        }