

class TemplateReActUserBirdInteract():
    """
    Template for the ReAct agent with the bird-interact specific interaction format.
    """
    def __init__(self, language: str, setting: str, context_mode: str = "transcript",
                 thoughts_kept: int = 1, brief_thoughts: bool = False, short_prompt: bool = False,
                 memory_plan: bool = False, memory_gaps: bool = False):
        self.language = language.upper()
        self.setting = setting
        # The layout the runner shows the conversation in, which the instructions and example match
        self.context_mode = context_mode
        self.thoughts_kept = max(1, thoughts_kept)
        self.brief_thoughts = brief_thoughts
        # The shorter instructions state the same rules, actions and costs in about half the tokens
        self.short_prompt = short_prompt
        # Both apply to the memory layout only
        self.memory_plan = memory_plan and context_mode == "memory"
        self.memory_gaps = memory_gaps and context_mode == "memory"

    def _history_note(self):
        if self.context_mode == "trimmed":
            return """
## What you see each turn
The history shows every earlier action with its observation. Only your latest thought is shown, because earlier thoughts are removed to save space. Always write a thought in your response.
""" if self.thoughts_kept == 1 else f"""
## What you see each turn
The history shows every earlier action with its observation. Only your last {self.thoughts_kept} thoughts are shown, because earlier thoughts are removed to save space. Always write a thought in your response.
"""
        if self.context_mode == "memory":
            return """
## What you see each turn
After your first action, the history is shown in three parts:
- `# Memory` holds everything you have learned so far, in the order you learned it: the schema, column meanings, knowledge names and definitions, query results, the user's answers and submission feedback. Each result is stored there once and stays there.
GAPS_LINE- `# Actions so far` lists every action you have taken.ACTIONS_PLAN
- LAST_TURN_LINE
Read the memory before acting. Everything in it is still true, so use it instead of looking the same thing up again.
PLAN_RULE""".replace("LAST_TURN_LINE", "`# Last turn` shows your latest thought, your latest action and its observation." if self.thoughts_kept == 1 else f"`# Last turns` shows your last {self.thoughts_kept} thoughts, each with its action and observation.").replace(
            "GAPS_LINE", "- `# Looked up and not found` lists every lookup of yours that returned nothing. You still do not know these things, unless the user has told you since.\n" if self.memory_gaps else "").replace(
            "ACTIONS_PLAN", " Under each action is the plan line you wrote that turn." if self.memory_plan else "").replace(
            "PLAN_RULE", "End every thought with one line that starts with `Plan:` and says, in a sentence or two, what you have settled and what you will do next. Your plan lines are kept and shown to you on later turns, so the rest of the thought can be short.\n" if self.memory_plan else "")
        return ""

    def _brief_tip(self):
        if not self.brief_thoughts:
            return ""
        return "- Keep each thought short: a few sentences on what you now know and what you will do next. A response that runs too long is cut off before its action, and a response with no action is a format error that costs budget.\n"

    def _schema_output(self):
        if self.context_mode == "transcript":
            return "string of database schema in DDL format with demo data."
        return "the tables with their columns, types and primary keys, one sample row per table, and the foreign keys."

    def _short_init_msg(self):
        return f"""You are a {self.setting} agent. You talk to a user and query a database to answer the user's question with one correct {self.language} query.

# Task
The user's question is ambiguous and may depend on external knowledge. Explore the database, ask the user what you cannot settle yourself, then submit your SQL. The user tests each submitted SQL and tells you whether it is correct. The task ends when a submission is correct or your budget runs out. Every action costs budget.

# Response format
You are a ReAct agent: you think, take one action, then read its observation, one step per response. Respond in exactly this format:
```
<thought>
your reasoning about the current state
</thought>
<interaction_object>
Environment or User
</interaction_object>
<action>
one action
</action>
```
{self._history_note()}
# Actions and costs
interaction_object `Environment`:
- `execute(sql)`: run {self.language} on the database and get the result. Cost 1.
- `get_schema()`: {self._schema_output()} Cost 1.
- `get_all_column_meanings()`: the meaning of every column in the database, which is long. Cost 1.
- `get_column_meaning(table_name, column_name)`: the meaning of one column. Cost 0.5.
- `get_all_external_knowledge_names()`: the list of external knowledge names. Cost 0.5.
- `get_knowledge_definition(knowledge_name)`: the definition of one external knowledge by name. Cost 0.5.
- `get_all_knowledge_definitions()`: every external knowledge name with its definition, which is long. Cost 1.
interaction_object `User`:
- `ask(question)`: ask the user to clarify an ambiguity in the question. Cost 2. EACH ask() MUST COVER EXACTLY ONE POINT, BECAUSE THE USER ANSWERS ONLY ONE POINT PER ask(), SO ASK ABOUT EACH AMBIGUITY SEPARATELY.
- `submit(sql)`: submit your SQL to the user, who tests it and gives feedback. Cost 3.
The sql or question MUST BE ONE STRING ENCLOSED IN QUOTES OR \"\"\"TRIPLE QUOTES\"\"\". A sql string may hold several commands separated by semicolons.

After each action a [SYSTEM NOTE] shows your remaining budget, for example "[SYSTEM NOTE: Remaining budget: 7.0/18.0]". Watch it, because when the budget runs out you must submit your final answer.

# Strategy
- First explore the schema, the column meanings and the external knowledge the question involves.
- FIGURE OUT THE USER'S REAL INTENT BY ASKING CLARIFYING QUESTIONS. IF YOU GUESS THE INTENT WRONG, YOUR SQL WILL BE WRONG.
- Spend actions carefully and keep track of your remaining budget.
- Make sure the SQL you submit is valid and answers every part of the question.
- An identical repeated lookup never returns new information. Repeating an action with exactly the same arguments costs its normal price and returns what you already have.
{self._brief_tip()}"""

    def get_init_msg(self):
        if self.short_prompt:
            return self._short_init_msg()
        return f"""You are a helpful {self.setting} agent that interacts with a user and a database to solve the user's question.

# Task Description
Your goal is to understand the user's ambiguous question involving the external knowledge retrieval and generate the correct SQL query to solve it. You can:
1. Interact with the user to ask clarifying questions to understand their request better or submit the SQL query to the user. The user will test your SQL correctness and give you feedback.
2. Interact with the {self.setting} environment ({self.language} db, column meaning file, external knowledge, and so on) to explore the database and get db relevant information.
- Termination condition: The interaction will end when you submit the correct SQL query or the user patience runs out.
- Cost of your action: each your action will cost a certain amount of user patience.

# You are a ReAct (Reasoning and then Acting) agent
This means you will first think about what to do next according to current observation, then take an action, and then get an observation from the environment or user. You can repeat this process, like "Observation" -> "Thought" -> "Action" -> "Observation" -> "Thought" -> "Action" -> "Observation" -> ...

## Interaction Format (Response Format)
Given previous interaction history, and current observation (from the your previous interaction (env or user) or the user's request at the beginning), you should respond using the following format:
```
<thought>
the agent's thought about the current state
</thought>
<interaction_object>
interaction_object
</interaction_object>
<action>
action
</action>
```
{self._history_note()}
## The interaction object and action space with cost
- interaction_object: `Environment`
    - action: `execute(sql)` to interact with {self.language} database.
        - inputs:
            - sql: string, {self.language} command to execute. Could contain multiple commands separated by semicolon. MUST BE IN ONE STRING, ENCLOSED BY TWO QUOTES OR \"\"\"YOUR SQL HERE\"\"\".
        - output: fetched result from {self.language} database.
        - cost: 1 cost
    - action: `get_schema()` to get the schema of the database.
        - output: {self._schema_output()}
        - cost: 1 cost
    - action: `get_all_column_meanings()` to get the meaning of all columns in the database.
        - output: string of all column meanings.
        - cost: 1 cost
    - action: `get_column_meaning(table_name, column_name)` to get the meaning of a column.
        - inputs:
            - table_name: string, name of the table to get column meaning.
            - column_name: string, name of the column to get meaning.
        - output: string of column meaning.
        - cost: 0.5 cost
    - action: `get_all_external_knowledge_names()` to get all external knowledge names.
        - output: list of string of external knowledge names.
        - cost: 0.5 cost
    - action: `get_knowledge_definition(knowledge_name)` to get external knowledge by name.
        - inputs:
            - knowledge_name: string, name of the external knowledge to get definition.
        - output: string of external knowledge definition.
        - cost: 0.5 cost
    - action: `get_all_knowledge_definitions()` to get all external knowledge names with definitions.
        - output: string of all external knowledge names with definitions.
        - cost: 1 cost
- interaction_object: `User`
    - action: `ask(question)` to ask user for clarification. If you find the user's question is ambiguous, you should ask user for clarification to figure out the user's real intent. TO REDUCE COST, YOU ARE ONLY ALLOWED TO ASK ONE QUESTION AT A TIME. EACH ask() MUST COVER EXACTLY ONE POINT, BECAUSE THE USER ANSWERS ONLY ONE POINT PER ask(), SO ASK ABOUT EACH AMBIGUITY SEPARATELY.
        - inputs:
            - question: string, question to ask user for clarification.
        - output: string of user's reply, to clarify the ambiguties in his/her question.
        - cost: 2 cost
    - action: `submit(sql)` to submit the SQL to the user. The user will test the SQL and give feedback.
        - inputs:
            - sql: string, SQL to submit to the user. Could contain multiple commands separated by semicolon. MUST BE IN ONE STRING, ENCLOSED BY TWO QUOTES OR \"\"\"YOUR SQL HERE\"\"\".
        - output: feedback from user about the submitted SQL.
        - cost: 3 cost

After each action, you'll see a [SYSTEM NOTE] showing how much patience remains (e.g. "[SYSTEM NOTE: Remaining user patience: 7/10]"). Pay close attention to this note as it indicates how many more interactions you can make. If patience runs out, the task ends and you'll need to submit your final answer.

# Important Strategy Tips
- First explore the database schema, column meaning and external knowledge to understand available tables, columns and user query's involved external knowledge.
- FIGURE OUT THE USER'S REAL INTENT BY ASKING CLARIFYING QUESTIONS! IF YOU CANNOT FIGURE OUT THE USER'S REAL INTENT, YOU WILL PRODUCE WRONG SQL AND CAUSE MILLION DOLLARS LOSS TO OUR COMPANY, THEN YOU WILL BE FIRED!!! (TO REDUCE COST OF USER PATIENCE, YOU ARE ONLY ALLOWED TO ASK ONE QUESTION AT A TIME.)
- FIGURE OUT THE USER'S REAL INTENT BY ASKING CLARIFYING QUESTIONS! IF YOU CANNOT FIGURE OUT THE USER'S REAL INTENT, YOU WILL PRODUCE WRONG SQL AND CAUSE MILLION DOLLARS LOSS TO OUR COMPANY, THEN YOU WILL BE FIRED!!! (TO REDUCE COST OF USER PATIENCE, YOU ARE ONLY ALLOWED TO ASK ONE QUESTION AT A TIME.)
- Be efficient with your actions to conserve user patience
- Make sure your submitted SQL is valid and addresses all aspects of the question
- Keep track of your remaining user patience and prioritize your actions accordingly
- Be careful with the action of frequently get all column meanings and external knowledge definitions. It will return a long context to you.
- An identical repeated lookup never returns new information. Repeating an action with exactly the same arguments costs its normal price and returns what you already have.
{self._brief_tip()}"""

    def get_demos(self):
        if self.context_mode == "memory":
            demo = MEMORY_DEMO
            if self.memory_gaps:
                demo = demo.replace(
                    "# Actions so far\n1. get_schema()",
                    "# Looked up and not found\n- knowledge definition 'Full Moon Signal': no definition available to you\n\n# Actions so far\n1. get_schema()",
                ).replace(
                    "4. get_knowledge_definition('Calibrated Signal')\n5. ask(",
                    "4. get_knowledge_definition('Calibrated Signal')\n5. get_knowledge_definition('Full Moon Signal')\n6. ask(",
                ).replace(
                    "What I still do not know is which output fields to show",
                    "'Full Moon Signal' has no definition I can read, but the LunarStage column meaning already tells me how a full moon is stored, so that gap does not block me. What I still do not know is which output fields to show",
                )
            if self.memory_plan:
                for action, plan in MEMORY_DEMO_PLANS:
                    demo = demo.replace(action + "\n", action + "\n   Plan: " + plan + "\n", 1)
                demo = demo.replace(
                    "I need to ask the user for clarification.</thought>",
                    "I need to ask the user for clarification.\nPlan: Calibrated means strength > 10 and full moon is LunarStage 'Full'. Ask how many results, then which fields.</thought>",
                ).replace(
                    "so I ask the user about that one point.\n</thought>",
                    "so I ask the user about that one point.\nPlan: Three results sorted by strength is settled. Ask which fields to show, then test the query and submit.\n</thought>",
                ).replace(
                    "so I submit it.\n</thought>",
                    "so I submit it.\nPlan: Everything is settled. Submit the tested query.\n</thought>",
                )
            return demo
        demo = """### A TOY Example Interaction ###

User's Question: Find several calibrated alien signals detected by the observatory during the full moon phase. Show their information.

<thought>
This query seems ambiguous. I need to understand:
1. Which database tables contain information about alien signals and observatories
2. How "full moon phase" is represented in the data
3. What "calibrated alien signals" means and how to measure their strength
4. What does "several" mean, 3 or more? and what information should I show?
Let me first check the database schema.
</thought>
<interaction_object>
Environment
</interaction_object>
<action>
get_schema()
</action>

Observation: Database schema showing tables: Observatories(ObservID, ObservStation, ObservDate, LunarStage, Signal), Signals(SignalID, SignalType, SignalStrength)...

<thought>
Now I can see there's an Observatories table with LunarStage field and a Signal field. There's also a Signals table with more details about signal strength. I need to understand what values the LunarStage field contains and how to identify a "full moon" phase.
</thought>
<interaction_object>
Environment
</interaction_object>
<action>
get_column_meaning('Observatories', 'LunarStage')
</action>

Observation: Full name: 'Lunar Stage'. Explanation: Current lunar phase during observation. Values include: 'New', 'Waxing Crescent', 'First Quarter', 'Waxing Gibbous', 'Full', 'Waning Gibbous', 'Last Quarter', 'Waning Crescent'.

<thought>
Great, I now know "Full" represents the full moon phase in the LunarStage column. Now I need to understand what "calibrated alien signals" means and how their strength is measured. Let me check if there's any external knowledge that could help.
</thought>
<interaction_object>
Environment
</interaction_object>
<action>
get_all_external_knowledge_names()
</action>

Observation: ["Alien Signal Classification", "Lunar Phase Effects", "Calibrated Signal"]

<thought>
There's knowledge about "Calibrated Signal" that seems directly relevant to the user's question about "calibrated alien signals". Let me check that information.
</thought>
<interaction_object>
Environment
</interaction_object>
<action>
get_knowledge_definition('Calibrated Signal')
</action>

Observation: {
  "id": 3,
  "knowledge": "Calibrated Signal",
  "description": "Definition of calibrated signal",
  "definition": "Those signal with strength > 10."
}

<thought>
Now I understand that "calibrated alien signals" refers to signals with strength > 10. But I am not sure how many results does the user want. I need to ask the user for clarification.
</thought>
<interaction_object>
User
</interaction_object>
<action>
ask('How many results do you mean by "several"?')
</action>

Observation: User's Response: I want three results sorted by signal strength.

<thought>
What output field should I show? I need to ask the user for clarification.
</thought>
<interaction_object>
User
</interaction_object>
<action>
ask('Do you want to get the signal name and signal strength?')
</action>

Observation: User's Response: I just want the signal id.

<thought>
Now I have all the information needed to write the SQL query. I need to:
1. Join the Observatories and Signals tables
2. Filter for observations during the Full moon phase
3. Filter for signals with strength > 10
4. Sort by signal strength
5. The user want the top 3 results with just the signal id
</thought>
<interaction_object>
Environment
</interaction_object>
<action>
execute("SELECT s.SignalID FROM Observatories o JOIN Signals\n s ON o.Signal = s.SignalID WHERE o.LunarStage = \'Full\' AND s.SignalStrength > 10 ORDER BY s.SignalStrength DESC LIMIT 3")
</action>

Observation: [(12,), (11,), (10,)]

<thought>
I found the signal ids of the top 3 calibrated alien signals detected during full moon phases. Let me submit this SQL to the user.
</thought>
<interaction_object>
User
</interaction_object>
<action>
submit('SELECT s.SignalID FROM Observatories o JOIN Signals s ON o.Signal = s.SignalID WHERE o.LunarStage = \'Full\' AND s.SignalStrength > 10 ORDER BY s.SignalStrength DESC LIMIT 3')
</action>

Observation: Your SQL is correct! Now, here's a follow-up question from user: Can you also count how many distinct calibrated signals were detected during full moon phases?
...

### END OF TOY EXAMPLE INTERACTION ###
"""
        return demo

    def get_query_msg(self, query):
        return f"""# -----TASK START-----\nNow, let's start with the user's question that may exist ambiguities and require external knowledge understanding to solve. (EACH TIME GIVE ONE ROUND RESPONSE, END YOUR RESPONSE AT ... '</action>' OTHERWISE YOU WILL BE FIRED!!!) \n\nUser's Question: {query}\n:
"""


MEMORY_DEMO = """### A TOY Example ###
This example shows what you see partway through a task and a good response to it.

User's Question: Find several calibrated alien signals detected by the observatory during the full moon phase. Show their information.

# Memory
## Schema
Tables as name(column type, ...), where PK marks the primary key, each with one sample row:
Observatories(ObservID integer PK, ObservStation text, ObservDate text, LunarStage text, Signal integer)
  row: 1 | Station-A | 2024-01-25 | Full | 12
Signals(SignalID integer PK, SignalType text, SignalStrength real)
  row: 12 | Narrowband | 14.2
Foreign keys:
Observatories.Signal -> Signals.SignalID

## Column meaning 'Observatories', 'LunarStage'
Full name: 'Lunar Stage'. Explanation: Current lunar phase during observation. Values include: 'New', 'Waxing Crescent', 'First Quarter', 'Waxing Gibbous', 'Full', 'Waning Gibbous', 'Last Quarter', 'Waning Crescent'.

## Knowledge names
["Alien Signal Classification", "Lunar Phase Effects", "Calibrated Signal"]

## Knowledge definition 'Calibrated Signal'
{"id": 3, "knowledge": "Calibrated Signal", "description": "Definition of calibrated signal", "definition": "Those signal with strength > 10."}

## User answer
Q: 'How many results do you mean by "several"?'
A: User's Response: I want three results sorted by signal strength.

# Actions so far
1. get_schema()
2. get_column_meaning('Observatories', 'LunarStage')
3. get_all_external_knowledge_names()
4. get_knowledge_definition('Calibrated Signal')
5. ask('How many results do you mean by "several"?')

# Last turn
<thought>Now I understand that "calibrated alien signals" refers to signals with strength > 10. But I am not sure how many results the user wants. I need to ask the user for clarification.</thought>
<interaction_object>User</interaction_object>
<action>ask('How many results do you mean by "several"?')</action>

Observation: User's Response: I want three results sorted by signal strength.

[SYSTEM NOTE: Remaining budget: 13.5/18.0]

A good response at this point:

<thought>
My memory has the schema, the meaning of LunarStage ('Full' is the full moon), the definition of a calibrated signal (strength > 10) and the user's answer that "several" means three results sorted by signal strength. I do not need to look any of these up again. What I still do not know is which output fields to show, so I ask the user about that one point.
</thought>
<interaction_object>
User
</interaction_object>
<action>
ask('Do you want to get the signal name and signal strength?')
</action>

Later in the same task the memory also holds the user's answer "I just want the signal id." and the result of a test query, [(12,), (11,), (10,)]. A good response then:

<thought>
Everything I need is in memory: the join between Observatories and Signals, the 'Full' lunar stage, strength > 10, the top three by signal strength and only the signal id. My test query returned three ids, so I submit it.
</thought>
<interaction_object>
User
</interaction_object>
<action>
submit('SELECT s.SignalID FROM Observatories o JOIN Signals s ON o.Signal = s.SignalID WHERE o.LunarStage = \'Full\' AND s.SignalStrength > 10 ORDER BY s.SignalStrength DESC LIMIT 3')
</action>

### END OF TOY EXAMPLE ###
"""

# The plan line shown under each numbered action of the memory example when plan lines are on
MEMORY_DEMO_PLANS = [
    ("1. get_schema()", "Read the schema, then find how a full moon and a calibrated signal are stored."),
    ("2. get_column_meaning('Observatories', 'LunarStage')", "The tables are Observatories and Signals. Check LunarStage values."),
    ("3. get_all_external_knowledge_names()", "Full moon is LunarStage 'Full'. Look for knowledge about calibrated signals."),
    ("4. get_knowledge_definition('Calibrated Signal')", "'Calibrated Signal' is listed. Read its definition."),
]
