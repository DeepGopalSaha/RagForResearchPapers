from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from pathlib import Path
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
import re

load_dotenv()

class Ingestion:
    SECTION_REGEX = re.compile(
        r"^\s*(abstract|introduction|related work|background|methodology|methods|"
        r"approach|model|system model|problem formulation|experiments?|evaluation|"
        r"results?|discussion|analysis|implementation|conclusion|future work|references)\b",
        re.IGNORECASE
    )

    def __init__(self, pdf_dir: str):
        self.pdf_dir = Path(pdf_dir)
        self.docs_with_metadata = None
        self.splitted_docs = None
        self.embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vector_store = None

    def load_pdfs(self):
        if not self.pdf_dir.exists():
            raise ValueError(f"PDF directory does not exist: {self.pdf_dir}")

        loader = DirectoryLoader(
            path=str(self.pdf_dir),
            glob="*.pdf",
            loader_cls=PyPDFLoader
        )

        self.docs_with_metadata = loader.load()

        if not self.docs_with_metadata:
            raise ValueError("No PDF files found in the directory")

    def _detect_section(self, text: str) -> str:
        for line in text.splitlines()[:10]:
            match = self.SECTION_REGEX.match(line.strip())
            if match:
                return match.group(1).lower()
        return "unknown"

    def splitter(self):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=250,
            separators=["\n\n", "\n", ". ", " "]
        )

        chunks = splitter.split_documents(self.docs_with_metadata)

        for chunk in chunks:
            section = self._detect_section(chunk.page_content)
            chunk.metadata["section"] = section

        self.splitted_docs = chunks

    def buildVectorStore(self):
        self.vector_store = FAISS.from_documents(
            self.splitted_docs,
            self.embedding_model
        )

    def final_vector_store(self):
        if self.vector_store is None:
            self.load_pdfs()
            self.splitter()
            self.buildVectorStore()
        return self.vector_store


# ------------------------- RAG PIPELINE -------------------------

class RAGPdf:
    def __init__(self, pdf_dir: str):
        self.ingestion = Ingestion(pdf_dir)
        self.vector_store = self.ingestion.final_vector_store()
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 4})
        self.message_history = []

        prompt_path = Path(__file__).parent / "prompt.txt"
        with open(prompt_path, "r", encoding="utf-8") as f:
            self.prompt_text = f.read()

        self.prompt_template = PromptTemplate(
            template=self.prompt_text,
            input_variables=["context", "message_history", "user_query"]
        )

        llm_config = HuggingFaceEndpoint(
            repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
            task="text-generation",
            max_new_tokens=1024,
            temperature=0.2,
        )

        self.model = ChatHuggingFace(llm=llm_config)
        self.chain = self._build_chain()

    def _history_text(self) -> str:
        return "\n".join(
            f"User: {q}\nAssistant: {a}"
            for q, a in self.message_history
        )

    def _retrieve(self, question: str):
        docs = self.retriever.invoke(question)
        citations, formatted = set(), []

        for doc in docs:
            src = Path(doc.metadata.get("source", "unknown")).name
            page = doc.metadata.get("page", 0) + 1
            section = doc.metadata.get("section", "unknown")

            citations.add(f"{src} | Section: {section} | Page {page}")

            formatted.append(f"[{src} | Section: {section} | Page {page}]\n{doc.page_content}")

        return {
            "context": "\n\n".join(formatted),
            "citations": "\n".join(sorted(citations))
        }

    def _build_chain(self):
        retrieve_and_history = RunnableParallel(
            question=RunnablePassthrough(),
            retrieval=RunnableLambda(lambda x: self._retrieve(x["question"])),
            history=RunnableLambda(lambda _: self._history_text())
        )

        build_prompt = RunnableLambda(
            lambda x: {
                "context": x["retrieval"]["context"],
                "message_history": x["history"],
                "user_query": x["question"]
            }
        )

        final_chain= retrieve_and_history | build_prompt | self.prompt_template | self.model | StrOutputParser()

        return final_chain

    def ask(self, question: str):
        answer = self.chain.invoke({"question": question})
        self.message_history.append((question, answer))
        citations = self._retrieve(question)["citations"]
        return {
            "answer": answer,
            "citations": citations
        }


def run_cli():
    pdf_dir = input("Enter PDF directory path: ").strip()
    rag = RAGPdf(pdf_dir)

    while True:
        q = input("Ask (or 'exit'): ")
        if q.lower() == "exit":
            break
        result = rag.ask(q)
        print("\n", result["answer"])
        print("\nSources:\n", result["citations"])


if __name__ == "__main__":
    run_cli()
