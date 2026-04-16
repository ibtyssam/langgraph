from dotenv import load_dotenv
import os

from langchain.tools import tool
from langchain_community.vectorstores import Chroma
from langchain_core.tools import create_retriever_tool
from langchain_openai import ChatOpenAI
from langchain_openai.embeddings import OpenAIEmbeddings

try:
    from langchain.agents import create_agent as _create_agent

    def build_agent(model, tools, system_prompt):
        return _create_agent(model=model, tools=tools, system_prompt=system_prompt)
except ImportError:
    from langgraph.prebuilt import create_react_agent as _create_agent

    def build_agent(model, tools, system_prompt):
        return _create_agent(model=model, tools=tools, prompt=system_prompt)


load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise RuntimeError(
        "OPENAI_API_KEY is missing. Add it to your environment or .env file, then rerun."
    )

chunks = [
    "je m'applle Ibtyssam Abdellaoui, je suis etudiante en 4eme annee a l'ecole marocaine des sciences de l'ingenieur.",
    "j'ai 22 ans et je suis passionnee par le developpement web et l'intelligence artificielle.",
    "j'ai realise plusieurs projets dans ces domaines et je cherche toujours de nouvelles opportunites pour apprendre et grandir.",
    "je suis une personne dynamique, curieuse et motivee qui aime relever les defis et travailler en equipe.",
]

embedding_model = OpenAIEmbeddings(api_key=openai_api_key)
vector_store = Chroma.from_texts(
    texts=chunks,
    collection_name="cv_profile",
    embedding=embedding_model,
)
retriever = vector_store.as_retriever()
retriever_tool = create_retriever_tool(
    retriever,
    name="cv_retriever",
    description="Retrieve information about Ibtyssam from the CV profile.",
)


@tool
def get_employee_info(name: str):
    """Get employee information: name, salary, seniority."""
    return {"name": name, "salary": 12000, "seniority": 5}


@tool
def send_email(email: str, subject: str, content: str):
    """Send an email with subject and content."""
    return f"Email sent to {email} with subject {subject} and content {content}"


llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=openai_api_key)
graph = build_agent(
    model=llm,
    tools=[send_email, get_employee_info, retriever_tool],
    system_prompt="Answer user queries using the provided tools.",
)
