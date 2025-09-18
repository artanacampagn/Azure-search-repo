'''Demo for search on Azure.'''

# import functions
from sentence_transformers import SentenceTransformer, CrossEncoder
from helper_functions import *
import streamlit as st
from azure.cosmos import CosmosClient

# set title
st.title("Azure Search Example")

# Load configuration
env_name = ".env"
config = load_config(env_name)

# Create the Azure Cosmos DB for NoSQL client for faster data loading
cosmos_client = CosmosClient(url=config["cosmos_conn"], credential=config["cosmos_key"])
db = cosmos_client.get_database_client(config["cosmos_database"])
movies_container = db.get_container_client(config["cosmos_collection"])

# load models
embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
# rerank_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

# set session state
if 'search_executed' not in st.session_state:
    st.session_state.search_executed = False
if 'search_results' not in st.session_state:
    st.session_state.search_results = []
if 'query' not in st.session_state:
    st.session_state.query = ""

# def function to rerun search on change in parameters
def rerun_search():
    """Re-runs the search when a parameter changes."""
    if st.session_state.query:
        st.session_state.search_results = search_selection(
            movies_container,
            st.session_state.query,
            num_results=st.session_state.num_results,
            method=st.session_state.search_approach,
            embedding_model=embedding_model,
            similarity_score=0.2
        )
        st.session_state.search_executed = True

# Sidebar settings
with st.sidebar:
    st.header("Settings")
    st.selectbox("Choose a search method", ["full-text", "vector", "hybrid"], key='search_approach', on_change=rerun_search)
    st.slider("Number of search results", min_value=1, max_value=10, value=5, key='num_results', on_change=rerun_search)

# Get search term
query = st.text_input("Enter your query:", value=st.session_state.query)

# run search on button press
if st.button("Search"):
    st.session_state.query = query
    if st.session_state.query:
        with st.spinner('Searching...'):
            # query CosmosDB if user entered a search term and pressed "Search"
            st.session_state.search_results = search_selection(
                container=movies_container,
                query=st.session_state.query,
                num_results=st.session_state.num_results,
                method=st.session_state.search_approach,
                embedding_model=embedding_model,
                similarity_score=0.2
             )
        st.session_state.search_executed = True
    else:
        st.session_state.search_results = []
        st.session_state.search_executed = False

# Display top results as search output
if st.session_state.search_executed:
    result_num = 1
    for result in st.session_state.search_results:
        # with st.expander(result["title"]):
        # with st.expander(f"Result {result_num}"):
        title = ""
        if st.session_state.search_approach == "vector":
            title = result.get("document", {}).get("title", "No Title")
        else:
            title = result.get("title", "No Title")

        with st.expander(f"Result {result_num}: {title}"):
            st.write(result)
        result_num += 1

# TODO: allow user to select which fields to keep (in SQL query)
# TODO: add option to query Azure AI search index instead -- maybe separate app?
# TODO: implement reranker
# TODO: add chatbot call to respond to natural language queries