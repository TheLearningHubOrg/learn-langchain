"""Stage 2: prompt templates, LCEL pipes and output parsers. Runs offline."""

from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel

from app.chains import TicketLabel, label_chain
from app.rules_model import RulesChatModel

# A chat prompt with a slot for prior turns.
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You answer questions about {product}. Be brief."),
        MessagesPlaceholder("history", optional=True),
        ("human", "{question}"),
    ]
)
print("input variables:", prompt.input_variables)  # ['product', 'question']; history is optional

value = prompt.invoke(
    {
        "product": "Acme Router",
        "history": [HumanMessage("Hi"), AIMessage("Hello! How can I help?")],
        "question": "How do I reset it?",
    }
)
for message in value.to_messages():
    print(f"  {message.type:>6}: {message.content}")

# Partial application: fix one variable now, supply the rest later.
acme_prompt = prompt.partial(product="Acme Router")
print("after partial:", acme_prompt.input_variables)

# The pipe operator builds a RunnableSequence: prompt -> model -> parser.
chain = acme_prompt | RulesChatModel() | StrOutputParser()
print("chain type:", type(chain).__name__)
print("answer:", chain.invoke({"question": "Hold the button for ten seconds. Then wait."}))

# JsonOutputParser returns a dict and can stream partial JSON objects.
json_model = FakeListChatModel(responses=['```json\n{"city": "Lisbon", "days": 3}\n```'])
trip = (ChatPromptTemplate.from_template("Plan a trip: {ask}") | json_model | JsonOutputParser()).invoke(
    {"ask": "3 days in Lisbon"}
)
print("json parser:", trip)  # markdown fences are stripped for you


# PydanticOutputParser validates against a model and explains the schema to the LLM.
class Trip(BaseModel):
    city: str
    days: int


parser = PydanticOutputParser(pydantic_object=Trip)
print("format instructions start:", parser.get_format_instructions()[:60], "...")
typed = (json_model | parser).invoke("ignored")  # FakeListChatModel cycles its responses
print("pydantic parser:", repr(typed))

# The starter's label chain uses the same pattern.
label = label_chain(RulesChatModel()).invoke({"text": "I can't sign in since the update"})
assert isinstance(label, TicketLabel)
print("ticket label:", label.model_dump())
