from scrutineer.rag import REFUSAL


def test_events_arrive_in_order_and_the_answer_is_checked(make_assistant):
    assistant = make_assistant("The limit is 80 km/h [1].")
    events = list(assistant.ask("What is the speed limit in the pit lane?"))
    assert [e["type"] for e in events] == ["sources", "token", "token", "done"]
    assert events[0]["sources"][0]["label"] == "Article B1.6.3"
    assert events[-1]["answer"] == "The limit is 80 km/h [1]."
    assert events[-1]["check"]["passed"]


def test_prompt_has_the_numbered_passages_and_the_question(make_assistant):
    assistant = make_assistant("80 [1].")
    list(assistant.ask("What is the speed limit in the pit lane?"))
    system, user = assistant.prompts[0]
    assert "Use only the numbered passages" in system["content"]
    assert "[1] Section B > B1.6.3\nA speed limit of 80km/h" in user["content"]
    assert user["content"].endswith("Question: What is the speed limit in the pit lane?")


def test_weak_passages_are_not_given_to_the_language_model(make_assistant):
    assistant = make_assistant("1600cc [1].")
    sources = list(assistant.ask("Engine cubic capacity?"))[0]["sources"]
    assert [s["label"] for s in sources] == ["Article C5.1.2"]
    assert "[1] " in assistant.prompts[0][1]["content"]
    assert "[2] " not in assistant.prompts[0][1]["content"]


def test_unrelated_question_is_refused_without_the_language_model(make_assistant):
    assistant = make_assistant("Canberra")
    done = list(assistant.ask("Capital of Australia?"))[-1]
    assert done["refused_by"] == "search"
    assert done["answer"] == REFUSAL
    assert assistant.prompts == []


def test_refusal_by_the_language_model_is_recognised(make_assistant):
    done = list(make_assistant(REFUSAL).ask("What is the fine in the pit lane?"))[-1]
    assert done["refused_by"] == "model"
    assert done["check"] is None
