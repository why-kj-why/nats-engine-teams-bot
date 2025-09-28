import os
from dotenv import load_dotenv
from logging import basicConfig, INFO
from pyodbc import connect

load_dotenv()

NLTK_DATA = os.getenv("NLTK_DATA")
TIKTOKEN_CACHE = os.getenv("TIKTOKEN_CACHE")

from llama_index.llms.azure_openai import AzureOpenAI

basicConfig(
    level = INFO,
    format = '%(asctime)s - %(levelname)s - %(message)s'
)

def return_nlr_for_query(question, sql_query, llm_creds, db_creds):

    DB_USERNAME = db_creds["DB_USERNAME"]
    PASSWORD = db_creds["DB_PASS"]
    SERVER = db_creds["DB_HOSTNAME"]
    DATABASE = db_creds["DB_DATABASE"]

    llm = AzureOpenAI(
        model = llm_creds["AZURE_OPENAI_MODEL_NAME"],
        engine = llm_creds["AZURE_OPENAI_ENGINE"],
        api_key = llm_creds["AZURE_OPENAI_KEY"],
        azure_endpoint = llm_creds["AZURE_OPENAI_ENDPOINT"],
        api_type = llm_creds["AZURE_OPENAI_TYPE"],
        api_version = "2024-03-01-preview",
        temperature = 0.3,
    )

    conn = connect(
        "Driver={ODBC Driver 18 for SQL Server};"
        f"Server={SERVER},1433;"
        f"Database={DATABASE};"
        f"UID={DB_USERNAME};"
        f"PWD={PASSWORD};"
        "TrustServerCertificate=yes;"
    )

    cursor = conn.cursor()
    cursor.execute(sql_query)
    output = cursor.fetchall()
    conn.commit()
    cursor.close()
    conn.close()

    language_prompt = f"""
        For the following question: {question}\n\n
        The data table response is: {output}\n\n
        Generate a natural language response to the question based on the provided data table\n
        Use the following SQL Server query as context for the natural language response generated: {sql_query}\n\n
        Do not perform any additional arithmetic operations on the data\n
        Do not provide any follow-up comments as part of the natural language response\n
    """

    ans = llm.complete(language_prompt)
    ans = ans.text
    return ans
