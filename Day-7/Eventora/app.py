import sys
import uuid
from langgraph.types import Command

try:
    from graph import graph
except RuntimeError as exc:
    print("\nEVENTORA — Configuration Required")
    print(exc)
    sys.exit(1)


def prompt_owner_decision() -> str:
    """Ask the owner/event manager for a clear yes/no decision."""
    while True:
        answer = input("Approve this event request? (yes/no): ").strip().lower()
        if answer in {"yes", "y", "no", "n"}:
            return answer
        print("Please enter 'yes' or 'no'.")


def main():
    print("\nEVENTORA — AI Event Management Assistant")
    print("Describe an event request. Type 'quit' to exit.")
    while True:
        try:
            message = input("\nCustomer: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nEventora: Thank you!")
            break

        if message.lower() in {"quit", "exit"}:
            print("Eventora: Thank you!")
            break
        if not message:
            print("Eventora: Please enter your event requirements.")
            continue

        # Each request uses a unique thread_id so checkpoints stay isolated per conversation.
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        try:
            result = graph.invoke({"message": message}, config)

            if "__interrupt__" in result:
                approval = result["__interrupt__"][0].value
                event = approval["event"]
                print("\nOWNER / EVENT MANAGER REVIEW")
                print(f"Customer : {event['customer_name']}")
                print(f"Event    : {event['event_type']}")
                print(f"Date     : {event['event_date']}")
                print(f"Location : {event['location']}")
                print(f"Guests   : {event['guest_count']}")
                print(f"Budget   : Rs. {event['budget']:,.2f}")
                print(f"Services : {', '.join(event['services'])}")

                answer = prompt_owner_decision()
                result = graph.invoke(Command(resume=answer), config)

            print("\nEventora:", result.get("reply", "The request has been processed."))
        except (KeyboardInterrupt, EOFError):
            print("\nEventora: Cancelled. Thank you!")
            break
        except Exception as exc:
            print("\nEventora: I couldn't prepare this request.")
            print("Please include customer name, event type, date, location, guest count, budget and services.")
            print("Technical detail:", exc)


if __name__ == "__main__":
    main()
