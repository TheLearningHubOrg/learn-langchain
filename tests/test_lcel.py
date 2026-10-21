"""
Unit test suite for the LangChain LCEL & Autonomous Agent Orchestration Engine.
Tests cover Runnable composition, Prompt formatting, Vector Retrieval, and ReAct loops.
"""

import unittest
from src.learn_langchain.lcel import (
    RunnableLambda,
    PromptTemplate,
    StrOutputParser,
    MockChatModel,
    AIMessage,
    RunnableParallel,
    Document,
    SimpleTextSplitter,
    VectorRetriever,
    Tool,
    AgentExecutor
)
from src.learn_langchain.roadmap import (
    LANGCHAIN_STAGES,
    get_completed_count,
    get_progress_percentage
)


class TestLangChainLCEL(unittest.TestCase):

    def test_prompt_template_formatting(self):
        tpl = PromptTemplate.from_template("Hello {name}, your role is {role}!")
        self.assertEqual(tpl.input_variables, ["name", "role"])
        formatted = tpl.invoke({"name": "Ada", "role": "Architect"})
        self.assertEqual(formatted, "Hello Ada, your role is Architect!")

    def test_prompt_template_missing_variable_raises(self):
        tpl = PromptTemplate.from_template("Translate {text} to {language}")
        with self.assertRaises(KeyError):
            tpl.invoke({"text": "Hello"})

    def test_pipe_composition_sequence(self):
        prompt = PromptTemplate.from_template("Question: {topic}")
        model = MockChatModel(responses={"Question: LCEL": "LCEL is composable."})
        parser = StrOutputParser()

        chain = prompt | model | parser
        res = chain.invoke({"topic": "LCEL"})
        self.assertEqual(res, "LCEL is composable.")

    def test_batch_and_streaming(self):
        def add_exclamation(x: str) -> str:
            return f"{x}!"

        runnable = RunnableLambda(add_exclamation)
        results = runnable.batch(["hello", "world"])
        self.assertEqual(results, ["hello!", "world!"])

        stream_chunks = list(runnable.stream("streaming test"))
        self.assertEqual(stream_chunks, ["streaming test!"])

    def test_runnable_parallel(self):
        parallel = RunnableParallel({
            "upper": lambda x: x.upper(),
            "length": lambda x: len(x),
            "prefix": lambda x: f"item:{x}"
        })
        out = parallel.invoke("antigravity")
        self.assertEqual(out["upper"], "ANTIGRAVITY")
        self.assertEqual(out["length"], 11)
        self.assertEqual(out["prefix"], "item:antigravity")

    def test_vector_retriever_ranking(self):
        docs = [
            Document("Python is an interpreted, high-level language.", {"id": 1}),
            Document("Rust offers memory safety without garbage collection.", {"id": 2}),
            Document("Docker containers package code with all dependencies.", {"id": 3})
        ]
        retriever = VectorRetriever(k=1)
        retriever.add_documents(docs)

        matched = retriever.get_relevant_documents("memory safety in Rust")
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched[0].metadata["id"], 2)

    def test_simple_text_splitter(self):
        splitter = SimpleTextSplitter(chunk_size=20, chunk_overlap=5)
        text = "This is a long sentence meant to test character splitting."
        chunks = splitter.split_text(text)
        self.assertTrue(len(chunks) > 1)
        self.assertTrue(all(len(c) <= 20 for c in chunks))

    def test_agent_executor_calculator(self):
        tools = [
            Tool("calculator", lambda expr: str(eval(expr)), "Calculates math.")
        ]
        agent = AgentExecutor(tools=tools, max_iterations=3)
        res = agent.run("Please calculate 42 * 2")
        self.assertIn("84", res["output"])
        self.assertEqual(len(res["steps"]), 1)
        self.assertEqual(res["steps"][0].action, "calculator")

    def test_agent_executor_search(self):
        tools = [
            Tool("search", lambda q: f"Result for {q}", "Search engine.")
        ]
        agent = AgentExecutor(tools=tools, max_iterations=3)
        res = agent.run("Query latest LLM benchmarks")
        self.assertIn("Result for Query latest LLM benchmarks", res["output"])
        self.assertEqual(res["steps"][0].action, "search")

    def test_roadmap_7_stages_completion(self):
        self.assertEqual(len(LANGCHAIN_STAGES), 7)
        self.assertEqual(get_completed_count(), 7)
        self.assertEqual(get_progress_percentage(), 100)


if __name__ == "__main__":
    unittest.main()
