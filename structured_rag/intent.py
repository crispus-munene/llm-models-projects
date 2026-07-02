from langchain_core.prompts import PromptTemplate
import re

# Query understanding and intent classification
class QueryIntent:
    """Class for classifying the intent of a user query."""
    def __init__(self, primary_entity, query_type, required_tables, complexity):
        self.primary_entity = primary_entity
        self.query_type = query_type
        self.required_tables = required_tables
        self.complexity = complexity

def classify_query_intent(query, llm, db_schema):
    """
    Analyze a natural language query to determine its intent.
    Helps us understand what the user asks for, whether they want to aggregate,
    filter for specific records, or join tables
    """

    intent_prompt = PromptTemplate.from_template(
        """You are an expert in SQL and database analysis.
        Given the following database schema and user question, classify the query intent.

        Database Schema:
        {schema}

        User Question:
        {question}

        Provide a structured analysis of the query intent.
        Primary entity: [The main entity being queried]
        Query type: [Type of query (aggregation, filtering, join, simple_retrieval)]
        Required tables: [Comma-separated list of tables needed to answer this query]
        Complexity: [Estimated complexity (simple, medium, complex)]
        """
    )

    chain = intent_prompt | llm
    result = chain.invoke({"schema": db_schema, "question": query})

    # Parse the output using regex
    primary_entity_match = re.search(r"Primary entity: (.+)", result.content)
    query_type_match = re.search(r"Query type: (.+)", result.content)
    tables_match = re.search(r"Required tables: (.+)", result.content)
    complexity_match = re.search(r"Complexity: (.+)", result.content)

    # Extract and process the matches
    primary_entity = primary_entity_match.group(1).strip() if primary_entity_match else "Unknown"
    query_type = query_type_match.group(1).strip() if query_type_match else "Unknown"
    tables_text = tables_match.group(1).strip() if tables_match else "Unknown"
    required_tables = [table.strip() for table in tables_text.split(',')]
    complexity = complexity_match.group(1).strip() if complexity_match else "Unknown"

    return QueryIntent(primary_entity, query_type, required_tables, complexity)

