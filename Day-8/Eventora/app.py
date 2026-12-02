import logging
import sys
import uuid
from pathlib import Path
import groq
from langgraph.types import Command
from langgraph.errors import GraphRecursionError

BASE_DIR = Path(__file__).resolve().parent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(BASE_DIR / "team.log", encoding="utf-8")],
)

try:
    from team import graph
except RuntimeError as exc:
    print(f"\nEventora AI: Configuration error — {exc}")
    sys.exit(1)


def show_event(event: dict) -> None:
    print("\nOWNER / EVENT MANAGER REVIEW")
    print(f"Customer : {event['customer_name']}")
    print(f"Event    : {event['event_type']}")
    print(f"Date     : {event['event_date']}")
    print(f"Location : {event['location']}")
    print(f"Guests   : {event['guest_count']}")
    print(f"Budget   : Rs. {event['budget']:,.2f}")
    print(f"Services : {', '.join(event['services'])}")


def prompt_owner_decision() -> str:
    while True:
        answer = input("Approve and save this event request? (yes/no): ").strip().lower()
        if answer in {"yes", "y", "no", "n"}:
            return answer
        print("Please enter 'yes' or 'no'.")


def main():
    print("\nWelcome to Eventora AI - Your Smart Event Planning Assistant!")
    print("Ask an event question, submit an event request, or request marketing copy. Type 'exit' or 'quit' to end.")

    pending_messages: list[str] = []

    while True:
        try:
            message = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nEventora AI: Thank you for using Eventora AI!")
            break

        if message.lower() in {"quit", "exit"}:
            print("Eventora AI: Thank you for using Eventora AI!")
            break
        if not message:
            print("Eventora AI: Please enter a message.")
            continue

        config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 15}
        payload = {
            "message": message,
            "enquiry_context": "\n".join(pending_messages),
            "done": [],
        }

        try:
            result = graph.invoke(payload, config)
            if "__interrupt__" in result:
                approval = result["__interrupt__"][0].value
                show_event(approval["event"])
                answer = prompt_owner_decision()
                result = graph.invoke(Command(resume=answer), config)

            if result.get("pending_enquiry"):
                pending_messages.append(message)
            else:
                pending_messages.clear()

            reply = result.get("reply") or "How can I assist with your event today?"
            print(f"\nEventora AI: {reply}")
        except (KeyboardInterrupt, EOFError):
            print("\nEventora AI: Request cancelled. Thank you!")
            break
        except GraphRecursionError:
            logging.exception("Supervisor exceeded the recursion limit")
            print("\nEventora AI: I couldn't complete that request. Please try phrasing it more clearly.")
        except groq.AuthenticationError:
            logging.exception("Groq authentication failed")
            print(
                "\nEventora AI: Groq authentication failed. Please check that GROQ_API_KEY in "
                "Day-8/Eventora/.env is valid and active."
            )
        except (groq.APIConnectionError, groq.APITimeoutError):
            logging.exception("Groq connection failed")
            print(
                "\nEventora AI: Could not connect to Groq right now. Please check your internet connection "
                "and try again."
            )
        except groq.RateLimitError:
            logging.exception("Groq rate limit exceeded")
            print("\nEventora AI: Groq rate limit reached. Please wait a moment and try again.")
        except groq.NotFoundError:
            logging.exception("Configured Groq model was not found")
            print(
                "\nEventora AI: The configured GROQ_MODEL was not found on Groq. "
                "Verify GROQ_MODEL in Day-8/Eventora/.env."
            )
        except groq.BadRequestError as exc:
            logging.exception("Groq rejected the request (BadRequestError)")
            print(
                "\nEventora AI: Groq could not process this request format. "
                f"Check team.log for details and verify GROQ_MODEL in Day-8/Eventora/.env. ({type(exc).__name__})"
            )
        except Exception as exc:
            logging.exception("Request failed")
            print(
                "\nEventora AI: Something went wrong while processing your request. "
                f"Check team.log and verify your .env / GROQ_API_KEY configuration. ({type(exc).__name__})"
            )


if __name__ == "__main__":
    main()
