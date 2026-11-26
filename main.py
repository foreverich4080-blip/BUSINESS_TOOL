import logging
import os
import time

import pytest # the library for testing.
from dotenv import load_dotenv
from openai import OpenAI


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

MODEL = "gpt-4o-mini"

logging.basicConfig(
    level=logging.INFO,
    filename="automation.log",
    format="%(asctime)s | %(levelname)s | %(message)s"
) # the loggin helps  in recording what the system actually does when you are not available to monitor it. It makes it easier for you to track the progress later and see exact problem happened when you were away.



# ============================================================
# OPENAI CLIENT
# ============================================================

def get_client():
    """Create the OpenAI client when it is actually needed."""

    api_key = os.getenv("OPENAI_KEY")

    if not api_key:
        raise ValueError("OPENAI_KEY not found in the .env file.")

    return OpenAI(api_key=api_key)


# ============================================================
# AI CALL WITH RETRY LOGIC
# ============================================================

def call_ai(messages, retries=3, delay=1, client=None):
    """
    Send a request to OpenAI.

    If the request fails, retry up to the specified number
    of times before raising the final error.
    """


    if client is None:
        client = get_client()

    for attempt in range(1, retries + 1):

        try:
            logging.info(
                f"AI request attempt {attempt}/{retries}"
            )

            response = client.chat.completions.create(
                model=MODEL,
                messages=messages
            )

            logging.info("AI request successful")

            return response.choices[0].message.content

        except Exception as error:

            logging.warning(
                f"AI request failed on attempt "
                f"{attempt}/{retries}: {error}"
            )

            if attempt == retries: # all retries has been done and no results yet.
                logging.exception(
                    "AI request failed after all retries"
                )
                raise

            time.sleep(delay)


# ============================================================
# STEP 1 — RESEARCH
# ============================================================

def research(topic, ai_function=call_ai):
    """Research the given topic."""

    if not topic or not topic.strip():
        raise ValueError("Topic cannot be empty.")

    logging.info(f"Research started | topic={topic}")

    messages = [
        {
            "role": "system",
            "content": (
                "You are a specialized researcher focused on "
                "Kenyan business and technology markets."
            )
        },
        {
            "role": "user",
            "content": (
                "Research the following topic for a Kenyan business "
                "audience. Provide useful background information, "
                "important facts, opportunities, challenges, and "
                f"relevant context.\n\nTopic: {topic}"
            )
        }
    ]

    result = ai_function(messages)

    logging.info("Research completed")

    return result


# ============================================================
# STEP 2 — SUMMARIZE
# ============================================================

def summarize(raw_text, ai_function=call_ai):
    """Summarize research into exactly five points."""

    if not raw_text or not raw_text.strip():
        raise ValueError("Research text cannot be empty.")

    logging.info("Summarization started")

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert editor. Extract the most "
                "important information from the research."
            )
        },
        {
            "role": "user",
            "content": (
                "Summarize the research into exactly 5 concise "
                "bullet points.\n\n"
                f"{raw_text}"
            )
        }
    ]

    result = ai_function(messages)

    logging.info("Summarization completed")

    return result


# ============================================================
# STEP 3 — FORMAT OUTPUT
# ============================================================

def format_output(summary, ai_function=call_ai):
    """Turn the summary into a professional business brief."""

    if not summary or not summary.strip():
        raise ValueError("Summary cannot be empty.")

    logging.info("Formatting started")

    messages = [
        {
            "role": "system",
            "content": (
                "You are a professional business communications writer."
            )
        },
        {
            "role": "user",
            "content": (
                "Turn the following points into a concise, "
                "professional two-paragraph business brief. "
                "Make it clear, useful, and suitable for a "
                "Kenyan business audience.\n\n"
                f"{summary}"
            )
        }
    ]

    result = ai_function(messages)

    logging.info("Formatting completed")

    return result


# ============================================================
# COMPLETE PIPELINE
# ============================================================

def run_pipeline(topic, ai_function=call_ai):
    """Run the complete three-step AI workflow."""

    try:

        logging.info(
            f"Pipeline started | topic={topic}"
        )

        print(f"[1/3] Researching: {topic}")

        raw = research(
            topic,
            ai_function
        )

        print("[2/3] Summarizing...")

        summary = summarize(
            raw,
            ai_function
        )

        print("[3/3] Formatting...")

        final = format_output(
            summary,
            ai_function
        )

        logging.info(
            "Pipeline completed successfully"
        )

        return final

    except Exception as e:

        logging.exception(
            f"Pipeline failed | topic={topic} | error={e}"
        )

        return (
            "Pipeline failed. "
            "Check automation.log for details."
        )


# ============================================================
# FAKE AI FOR TESTING
# ============================================================

def fake_ai(messages):
    """
    Fake AI response.

    This allows us to test the application without
    making real OpenAI API calls.With these we can test the tool even without having to pay for it.
    """

    return (
        "This is a successful fake AI response "
        "used for testing the application."
    )


# ============================================================
# FAKE CLIENT FOR RETRY TEST
# ============================================================

class FakeMessage:

    content = "Success after retry."


class FakeChoice:

    message = FakeMessage()


class FakeResponse:

    choices = [FakeChoice()]


class FakeCompletions:

    def __init__(self):
        self.attempts = 0

    def create(self, model, messages):

        self.attempts += 1

        # Fail twice, then succeed
        if self.attempts < 3:
            raise Exception("Temporary AI failure")

        return FakeResponse()


class FakeChat:

    def __init__(self):
        self.completions = FakeCompletions()


class FakeClient:

    def __init__(self):
        self.chat = FakeChat()


# ============================================================
# TEST 1 — NORMAL INPUT
# ============================================================

def test_research_normal_input():

    result = research(
        "AI opportunities for Kenyan businesses",
        fake_ai
    )

    assert result is not None
    assert len(result) > 10


# ============================================================
# TEST 2 — EMPTY INPUT
# ============================================================

def test_research_empty_input():

    with pytest.raises(ValueError):

        research(
            "",
            fake_ai
        )


# ============================================================
# TEST 3 — INVALID INPUT
# ============================================================

def test_research_invalid_input():

    with pytest.raises(ValueError):

        research(
            "   ",
            fake_ai
        )


# ============================================================
# TEST 4 — SUMMARIZATION
# ============================================================

def test_summarize():

    result = summarize(
        "AI can help Kenyan businesses automate repetitive work.",
        fake_ai
    )

    assert result is not None
    assert len(result) > 10


# ============================================================
# TEST 5 — FORMATTING
# ============================================================

def test_format_output():

    result = format_output(
        "AI creates opportunities for Kenyan businesses.",
        fake_ai
    )

    assert result is not None
    assert len(result) > 10


# ============================================================
# TEST 6 — COMPLETE PIPELINE
# ============================================================

def test_pipeline():

    result = run_pipeline(
        "AI opportunities in Kenya",
        fake_ai
    )

    assert result is not None
    assert len(result) > 10


# ============================================================
# TEST 7 — RETRY LOGIC
# ============================================================

def test_retry_logic():

    fake_client = FakeClient()

    result = call_ai(
        [
            {
                "role": "user",
                "content": "Test"
            }
        ],
        retries=3,
        delay=0,
        client=fake_client
    )

    assert result == "Success after retry."

    assert (
        fake_client.chat.completions.attempts
        == 3
    )


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    topic = input(
        "Enter a topic to research: "
    ).lower().strip()

    if not topic:

        print(
            "Error: topic cannot be empty."
        )

    else:

        result = run_pipeline(topic)

        print("\n")
        print("=" * 60)
        print("FINAL PROFESSIONAL OUTPUT")
        print("=" * 60)
        print()

        print(result)