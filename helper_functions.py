# helper functions
import logging

def generate_local_embeddings(text, model):
    """Function to generate embeddings locally"""
    try:        
        embeddings = model.encode(text)
        return embeddings.tolist()
    except Exception as e:
        # Log the exception with traceback for easier debugging
        logging.error("An error occurred while generating embeddings.", exc_info=True)
        raise


def vector_search(container, vectors, similarity_score=0.02, num_results=5):
    """Perform a vector search against items in the cosmosDB container"""
    results = container.query_items(
        query=f'''
        SELECT TOP {num_results} c.title, c.overview, VectorDistance(c.local_vector, {vectors}) as SimilarityScore 
        FROM c
        WHERE VectorDistance(c.local_vector, {vectors}) > {similarity_score}
        ORDER BY VectorDistance(c.local_vector, {vectors})
        ''',
        enable_cross_partition_query=True,
        populate_query_metrics=True
    )
    results = list(results)
    formatted_results = [{'SimilarityScore': result.pop('SimilarityScore'), 'document': result} for result in results]

    return formatted_results


def full_text_search(container, query: str, num_results: int = 5):
    """Perform a full-text search against items in the CosmosDB container"""
    results = container.query_items(
        query=f'''
        SELECT TOP {num_results} *
        FROM c 
        ORDER BY RANK FullTextScore(c.overview, '{query}')
        ''',
        enable_cross_partition_query=True,
        populate_query_metrics=True
    )
    return list(results)


def hybrid_search(container, query: str, embedding_model: str, num_results: int = 5):
    """Perform a hybrid search against items in the CosmosDB container"""
    # generate embedding
    query_embedding = generate_local_embeddings(query, embedding_model)
    # query db
    results = container.query_items(
        query=f'''
        SELECT TOP {num_results} * 
        FROM c
        ORDER BY RANK RRF(VectorDistance(c.local_vector, {query_embedding}), FullTextScore(c.overview, '{query}'))
        ''',
        enable_cross_partition_query=True,
        populate_query_metrics=True
    )
    results = list(results)
    return results

def search_selection(
        container, 
        query, 
        num_results: int = 5, 
        method: str = 'full-text', 
        embedding_model: str = None, 
        similarity_score: float = 0.2
    ):
    if method=="vector":
        query_embeddings = generate_local_embeddings(query, embedding_model)
        return vector_search(
            container, 
            query_embeddings, 
            similarity_score = 0.2, 
            num_results = num_results
        )
    elif method=="full-text":
        return full_text_search(
            container, 
            query, 
            num_results = num_results
        )
    elif method=="hybrid":
        return hybrid_search(
            container, 
            query, 
            embedding_model,
            num_results = num_results
        )
    else:
        raise ValueError("Invalid search method selected")

def load_config(env_name):
    from dotenv import dotenv_values
    config = dotenv_values(env_name)
    return {
        "cosmos_conn": config['cosmos_uri'],
        "cosmos_key": config['cosmos_key'],
        "cosmos_database": config['cosmos_database_name'],
        "cosmos_collection": config['cosmos_collection_name'],
        "cosmos_local_vector_property_name": config['cosmos_local_vector_property_name']
    }