"""Run the single-shot baselines S0 and S0-oracle, which write one SQL query from one prompt.

S0 sees the question, the schema and the public knowledge base. S0-oracle also sees every hidden
fact the user simulator could reveal, but never the reference SQL. Both make one model call per
task with no tools, questions or retries, so their scores bracket what interaction can add.
"""
